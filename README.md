# Ekit

**NPC decisions a designer can tune and a build can test.** Ekit is a C
library that decides what every NPC of a role does (verb, target, waypoint)
from one readable text file per role, inside the frame budget you give it,
and gives the same answer, bit for bit, on every machine.

```text
action flee
  feature hp_ratio -2.0
  feature threat_level 8.0 curve logistic mid=0.7 k=8   # fear kicks in, then saturates
```

- **One text brain per role.** Utility scores with response curves, a
  supervisor (legal verbs, safe and survive actions, interrupts), playstyles,
  goals with plans, verb x target scoring. Errors name the line:
  `brain line 42: unknown curve 'logistc'`.
- **Deterministic everywhere.** The decision path uses only exactly specified
  math (its own `exp`); a battle recorded on Linux re-decides to the same bits
  on macOS ARM and Windows in CI. Replays reproduce players' bugs; lockstep
  games can run the AI on every client.
- **Replays.** The game records its calls into a replay file; any machine
  re-decides it bit for bit (`ReplayFile::replay`, `ekt_replay_*`), life
  (goals, plans, remembered events) included. The
  separate, commercial Ekit Workbench builds on this: a decision viewer and
  designers' rules (`.checks`) run as pass/fail decision tests in CI.
- **Frame-safe.** Budgeted crowds with priority and starvation protection,
  squad followers that cost nothing, hot-swap that replays held-out rows
  before a new brain goes live, no heap allocation per call.
- **CPU first.** The CPU-only build is a 1 MB library with no GPU
  dependencies. An optional GPU path and helper process exist for very large
  crowds (they win above roughly 4,000 rows per frame, see `MEASUREMENTS.md`).

Use it from any language that can call C: `#include "ekt.h"`, link `libekt`
(`ekt.dll`). Each tagged release attaches prebuilt libraries for Windows,
macOS and Linux (full and CPU-only). Licence: MIT OR Apache-2.0.

Every designer line in one file: `examples/showcase_soldier.brain`.

```c
EktBrain *brain; EktAdapter *adapter; EktThinker *thinker;
ekt_brain_load_file("soldier.brain", &brain);
ekt_adapter_load_file("soldier.adapter", brain, &adapter);
ekt_thinker_create(brain, 512, 32, 1, &thinker);  /* 1 thread */
/* each frame: fill rows and candidates, then */
ekt_thinker_think_cpu(thinker, brain, state_version, adapter, rows, fields,
                      candidates, n, fresh, traces, 32, &report);
ekt_decisions_apply(&report, state_version, fresh, live, n);
```

Full walk-through: `crates/ekit-ffi/examples/c/think_cpu.c`. The rest of
this file is the reference.

## Layout

```
crates/
  ekit-core/   brains, CPU thinker, crowd, goals, replay, hot-swap; with the
                    `gpu` feature also the wgpu context, ring buffer and executor
  ekit-ffi/    C ABI over ekit-core (libekt: cdylib + staticlib), header include/ekt.h
  ekit-remote/ optional helper process: ekt-host binary + client over shared memory
```

Pinned: `wgpu = 30.0.1`. MSRV: Rust 1.88.

## Architecture

**Tensors (`ekit_core::tensor`).** `TensorStore` keeps every tensor's elements in one
contiguous `f32` arena; offsets, lengths, shapes and strides live in separate parallel
arrays (structure of arrays). Capacity is fixed at construction: inserting past it returns
`CapacityExceeded`, it never reallocates.

**Graph (`ekit_core::graph`).** A static dataflow graph (add, mul, matmul, and the row ops
relu, softmax, sum/max along the last axis or over all elements) built once and
shape-checked at build time. Values and nodes are SOA arrays in topological order.
`CpuExecutor` runs it with the reference kernels in `ekit_core::cpu`; these are the ground
truth for GPU tests.

**GPU context (`ekit_core::gpu::GpuContext`).** Headless instance/adapter/device. Returns
`CoreError::NoAdapter` instead of panicking when there is no adapter. wgpu's uncaptured
device errors are captured and surfaced as `CoreError::Device`.

**Ring buffer (`ekit_core::gpu`, `ring.rs`).** All GPU memory is allocated once in
`GpuEngine::new`:

| buffer          | usage                       | size                         |
|-----------------|-----------------------------|------------------------------|
| arena[frame]    | STORAGE, COPY_SRC, COPY_DST | arena segment                |
| uniforms        | UNIFORM, COPY_DST           | frames x dispatches x stride |
| upload[frame]   | MAP_WRITE, COPY_SRC         | uniform records + input data |
| readback[frame] | MAP_READ, COPY_DST          | output data                  |

Each frame acquires the next ring slot, waits for that slot's previous submission (its
fence), re-maps its upload buffer and resets bump cursors. Inputs and per-dispatch
parameters are written into the mapped upload buffer and copied to the GPU with
`copy_buffer_to_buffer`. `Queue::write_buffer` is deliberately not used because wgpu
creates a staging buffer on every call. One bind group per slot, created at init, binds
three **windows** of that slot's arena (a, b and out, each `binding_window_bytes()`
long) and one parameter record, all with **dynamic offsets**, so selecting a slot, a
tensor window or a dispatch never creates a bind group.

> **Ring-buffer rule:** no GPU buffer, bind group, pipeline or shader module is created or
> destroyed after `GpuEngine::new`. Frame work only sub-allocates ranges inside the fixed
> segments and recycles them when the slot's fence has signalled. Size the ring at init;
> if a graph doesn't fit, `prepare` returns `CapacityExceeded`. The ring never grows.

`GpuEngine::buffer_creations()` counts every buffer the engine creates. The
`ring_has_zero_allocations_after_init` test runs 300+ frames (some with two frames in
flight) and asserts that count, plus wgpu-hal's live buffer count, buffer memory, bind
group count and pipeline count (wgpu `counters` feature, enabled in dev-dependencies),
are unchanged after init.

Command encoders and command buffers are still created per frame, as wgpu requires. They
are command recording objects, not memory buffers.

**Kernels (`gpu/kernels.wgsl`).** The shader module, layouts and the seven pipelines are
created once per device: by the first `GpuEngine` built on a `GpuContext`, and shared
with every engine on clones of that context. The binding windows' `min_binding_size`
is one `f32`, not the engine's window size, so engines with different windows share
one layout. Some drivers compile a pipeline lazily at its first dispatch, per pipeline
object. On WARP (DX12's software adapter in Windows CI), the tiled matmul's first
dispatch took ~33 s, which every engine used to pay again.
`GpuEngine::resource_creations()` counts the shared objects only for the engine that
created them.

`add_main`, `mul_main`, `relu_main` (64-wide workgroups), `reduce_main` (64-wide
row/full sum, max and softmax exp-sum), `softmax_norm_main`,
`matmul_main` (8x8, naive) and `matmul_tiled_main` (default). All tensors are addressed
as element offsets into the bound arena segment.

Element-wise ops use a 2D grid: one 64-wide workgroup per 64 elements, `x` up to
`max_compute_workgroups_per_dimension` and as many rows `y` as needed. The shader
rebuilds the linear index from `groups_x`, which is passed in the params record. Any
element count a `Shape` allows (up to `u32::MAX`) gets a grid with `y <= 1025` at the
default 65535 limit. In practice, size is limited by the ring's arena segment (see below).

**Ops larger than one binding (`gpu/chunk.rs`).** Each tensor is reached through its own
storage-binding window: `min(max_storage_buffer_binding_size, arena segment,
EngineOptions::max_binding_bytes)` rounded down to `min_storage_buffer_offset_alignment`
(256 B by default, 32 B on lavapipe). The dynamic offset of each window is aligned down
from the tensor's start, and the shader adds the remaining element offset. At `prepare`,
an element-wise op whose a, b or out doesn't fit one window is split into sub-dispatches
of `(window - align) / 4` elements (a multiple of `align / 4`). Because chunk starts stay
congruent modulo the alignment, every chunk fits its window. Matmul keeps B in one window
and splits A and C by rows (a multiple of the 64-row tile, or the 8-row workgroup for the
naive kernel). Matmuls whose B, or a single row of A or C, exceed one window are rejected
at `prepare` with `CapacityExceeded`. All sub-dispatch params and window offsets are
computed in `prepare` and written per frame through the ring's upload path, like any other
dispatch, so chunking adds no buffers, bind groups or `write_buffer` calls. Each
sub-dispatch uses one params record, so `RingConfig::max_dispatches` bounds the total.

All three windows are bound `read_write`, even for inputs. wgpu-core rejects a buffer
used as both read-only and read-write storage in one dispatch, and a, b and out live in
the same arena buffer.

Each slot's arena is its own buffer, so the arena segment is bounded by `max_buffer_size`
(256 MiB in wgpu's defaults), not by the binding size. Graphs larger than that are
rejected with `CapacityExceeded`. A tensor spanning several buffers isn't supported. The
engine requests the adapter's own limits (`adapter.limits()`), so it gets the largest
values the device supports and never more.

Measured practical maxima, inputs and outputs all in the arena (`c = a + b` uses 12 B per
element):

| limits                                  | `c = a + b` elements | square matmul n | note |
|-----------------------------------------|----------------------|-----------------|------|
| wgpu defaults (128 MiB binding, 256 MiB buffer) | 22,369,621 (before: ~11.18M) | 4729 (before: 3344) | arena-bound, each tensor fits one window |
| lavapipe (128 MiB binding, 2 GiB - 1 buffer, 32 B align) | 178,956,968 (6 sub-dispatches each) | 5792 | B must fit one binding |

Tall matmuls go further: for example 200000x256x256 on lavapipe runs as 2 row chunks. Upload
and readback segments and `max_dispatches` must also be sized for the graph.

`matmul_tiled_main` runs a 16x16 workgroup (256 invocations) per 64x64 output tile. Each
invocation accumulates a 4x4 register block. K is consumed 16 at a time through two
`var<workgroup>` tiles (64x16 and 16x64 f32, 8 KiB total). Out-of-range loads read as
0, so any M/N/K works. It fits the WebGPU default limits in wgpu 30.0.1
(`max_compute_workgroup_storage_size` 16384, 16352 downlevel;
`max_compute_invocations_per_workgroup` 256), and `GpuEngine::new` checks the device's
limits. `prepare` rejects any grid over `max_compute_workgroups_per_dimension` (65535 by
default) with `CapacityExceeded`. With the tiled kernel that means N or M above
65535 x 64. Choose the kernel per plan with
`prepare_with(&graph, PlanOptions { matmul: MatmulKernel::Naive })`.

Benchmark: `cargo run --release -p ekit-core --example matmul_bench [--min-ms N] [sizes...]`
(naive and tiled matmul plus elementwise add/mul). Each row shows the end-to-end time of one
`run` (upload, dispatch, readback) and, if the adapter supports it, the GPU-only time of the
frame's compute pass.

**GPU timing (opt-in).** Set `ContextOptions { timestamp_queries: true, .. }` to request
`Features::TIMESTAMP_QUERY` (only if the adapter has it), then create the engine with
`GpuEngine::new_with(ctx, cfg, EngineOptions { gpu_timing: true })`. Each frame's compute
pass gets `ComputePassTimestampWrites` (begin/end) into a query set with two queries per
ring slot. `resolve_query_set` writes them into a resolve buffer, and they are copied into a
16-byte tail of the slot's readback buffer, so they come back through the same `map_async`
as the outputs. The query set and resolve buffer are created once in `new_with`; per frame
there is no allocation and no `write_buffer`. `last_gpu_time_ns()` returns ticks times
`Queue::get_timestamp_period()`. A pair that is zero or has end before begin is dropped and
counted in `invalid_timestamp_frames()`, because wgpu does not expose the counter's valid
bits and so a wrapped value can't be unwrapped. Both options default to off, and the
defaults and the C ABI are unchanged. When `TIMESTAMP_QUERY` is unavailable, `gpu_timing()`
is false and the bench prints `gpu timing: UNAVAILABLE` and reports end-to-end only.

**Map callbacks on a shared device.** wgpu-core's `Device::poll` collects ready callbacks and
fires them after it returns from the device lock, on the polling thread. So when several
engines share one device, our own `poll(Wait)` can return while another thread still holds
our buffer's map callback. Blocking readbacks, upload re-maps and `wait_async(None)` therefore
wait for the map flag itself (`GpuContext::wait_for_map`): after the GPU is idle they keep
polling and yielding, for at most 10 s, without allocating.

**FFI (`ekit-ffi`).** `extern "C"` functions with opaque handles (`EktEngine`, `EktGraph`,
`EktPlan`), create/destroy pairs, `EktStatus` error codes, and a per-thread last-error
message. Every entry point runs inside `catch_unwind`, so a panic comes back as
`EKT_STATUS_PANIC` and never unwinds into C. Op codes and status values coming from C are
taken as integers, so out-of-range values are rejected rather than causing UB.
`ekt_plan_run` rejects output views that overlap inputs or each other, and it doesn't
heap-allocate.

**Async frames (C ABI v2).** `ekt_plan_submit` copies inputs into the ring, submits, starts
the readback map and returns a `EktTicket` (plain 24-byte struct, no allocation).
`ekt_ticket_poll` checks without blocking (`PollType::Poll`), `ekt_ticket_wait` blocks with
an optional timeout, `ekt_ticket_read` copies the outputs and frees the slot, and
`ekt_ticket_release` drops a frame unread. At most `frames_in_flight` (default 2) tickets can
be outstanding; a submit that needs a slot still held by one returns `EKT_STATUS_BUSY`
without waiting. Each ticket is checked against the engine's own record of its slot (engine
id, slot, generation), so stale, foreign, released or already-read tickets return
`EKT_STATUS_INVALID_TICKET`. Handles are not thread-safe. Note: on lavapipe the driver's
`vkQueueSubmit` blocks until the previous submission finishes, so the second in-flight
submit can take as long as one frame there.

**Per-frame GPU budget (C ABI v3).** To run beside a game without stealing its frame time,
submit a plan as a budgeted job and call `tick` once per game frame:

```rust
let plan = engine.prepare_sliced(&graph, PlanOptions::default(), SliceOptions::default())?;
let ticket = engine.submit_budgeted(&plan, &inputs)?;  // copies inputs, no compute yet
// every frame:
let report = engine.tick(DEFAULT_TICK_BUDGET)?;          // never blocks on the GPU
if engine.poll_async(ticket)? { engine.read_async(&plan, ticket, &mut outputs)?; }
```

C: `ekt_plan_create(engine, graph, &slice, 0, &plan)`, `ekt_plan_submit_budgeted`, `ekt_engine_tick(engine, budget_ns,
&report)`, then the usual `ekt_ticket_poll`/`ekt_ticket_read`; see `examples/c/tick_loop.c`.

*Warm up at load.* A driver may compile a pipeline at its first dispatch (on Windows WARP the
tiled matmul's first dispatch has taken tens of seconds), so that hitch must not land in a tick.
Call `engine.warmup()` / `ekt_engine_warmup(engine, &report)` once at load, before play: it runs
every kernel pipeline twice on tiny graphs, creates no GPU buffers, and reports each first and
second run time so a log shows where the hitch went.

- *Slicing at prepare time.* `prepare_sliced` cuts element-wise ops into dispatches of at most
  `max_elementwise_elems` and matmuls into blocks of whole output tiles with at most
  `max_matmul_macs` multiply-adds (row blocks, or row x column blocks when one row of tiles is
  already too big; the kernels take the full row stride of B and C in `Params::len`). The
  plan stores the flat dispatch list; ticks only walk it with a cursor. Results are
  bit-identical to the unsliced plan (same kernels, same per-element summation order) unless
  the matmul is split along K (see the dispatch cap below), and a sliced plan also works with
  `run`/`submit_async`. `prepare_sliced` applies the default 2 ms dispatch cap.
- *Tick.* If the previous slice is still running, `tick` only polls (`waiting_for_gpu`), so at
  most one slice is queued and the engine never runs more than about one budget ahead. Otherwise
  it records the oldest job's next dispatches into one compute pass, as many as the cost model
  predicts fit in the budget, but always at least one, because a dispatch can't be split.
  The last slice also records the output copies; the ticket becomes readable when it finishes.
- *Cost model.* Per kernel (add, mul, naive matmul, tiled matmul, relu, reduce-sum,
  reduce-max, softmax exp-sum, softmax normalize; `TICK_KERNELS` = 9): ns per element, per
  multiply-add or per row-op unit. It starts from a conservative prior (25, 25, 15, 10 ns, and
  25, 50, 50, 60, 60 ns for the row ops). That is the WARP
  CPU rasterizer's order of magnitude, so on faster adapters a slice under-fills the budget until
  calibrated. With `EngineOptions::gpu_timing` and `TIMESTAMP_QUERY`, every slice's pass is timed
  (same per-slot query pair and readback tail as frame timing), and each kernel's rate is
  corrected in log space by the measured/predicted ratio, weighted by the kernel's share of the
  slice's prediction (step 0.5, ratio clamped to 1e-4..1e4). Without timestamps (e.g. Apple
  paravirtual Metal) the prior is kept, and the one-slice-in-flight rule is the only throttle.
  `tick_cost_model()` shows the current rates.
- *Slots.* A job owns its ring slot (its arena holds the intermediates) until its ticket is
  read or released, also after its last slice was submitted. `run`, `submit` and
  `submit_async` skip reserved slots and return `Busy` only when no other slot is usable.
  With `frames_in_flight = 1`, a job blocks every other frame until it is read.
- *No allocation in the engine's tick path.* No buffers, bind groups or query sets are created
  and no `write_buffer` is used. wgpu itself heap-allocates when it encodes and submits
  a command buffer and registers the map callback; `tests/tick_alloc.rs` measures this, and
  checks that the live heap doesn't grow across jobs.
- *Limits.* A single dispatch is never interrupted, so one slice can exceed the budget by up to
  one dispatch (choose `SliceOptions` for the slowest target). wgpu has no queue priorities,
  so a slice competes with the game's GPU work rather than yielding to it. Jobs are served
  oldest first, one job per tick.

**Per-dispatch time cap (C ABI v4).** A dispatch can't be interrupted, so a long one stalls the
game's GPU work (and, at about 2 s, trips the Windows TDR). `prepare_capped(graph, opts, slice,
cap)` builds a plan in which no single dispatch is *estimated* to run longer than `cap` (default
`DEFAULT_DISPATCH_CAP` = 2 ms for `prepare_sliced`; hard ceiling `MAX_DISPATCH_CAP` = 100 ms). The
plan works with every path: `run`, `submit`, `submit_async`, `submit_budgeted`.

```rust
let plan = engine.prepare_capped(&graph, PlanOptions::default(), None, Duration::from_micros(500))?;
engine.run(&plan, &inputs, &mut outputs)?;           // or submit_budgeted + tick
if !engine.plan_within_cap(&plan) { /* re-prepare outside the frame loop */ }
```

C: `ekt_plan_create(engine, graph, slice_or_NULL, cap_ns, &plan)`,
`ekt_plan_within_cap`, `ekt_engine_cap_stats`; `EktTickReport` gained
`previous_slice_max_dispatch_ns`, `cap_overruns` and `worst_dispatch_ns` (hence ABI 4).

- *Estimate.* A dispatch's cost is a fixed per-dispatch overhead plus its padded work (elements
  rounded up to 64-wide workgroups; matmul MACs with rows and columns rounded up to whole tiles,
  64 tiled or 8 naive, and K to whole K-steps, 16 tiled or 1 naive) times the kernel's
  *conservative* rate: the larger of a decaying peak of observed rates (starting at the prior,
  decay 0.9 per slice, one slice lifting it to at most 4x the average) and 1.5x their moving
  average, both computed from measured time minus dispatches x overhead (floored at 1/16 of it),
  so the overhead is not counted twice. Tick budgets keep using gross average rates. The overhead
  (`TickCostModel::dispatch_overhead_ns`) is measured once at engine creation when GPU timing is
  on: the fastest of 7 timed one-dispatch frames of a 64-element add, after a warm-up (0 without
  timing; contention only adds time, and an inflated overhead would make small caps
  unsatisfiable). It matters for small caps; a cap at or below it rejects every op.
- *Splitting.* Element-wise ops are chunked. Matmuls are split by rows, then one-tile-high column
  blocks, then **K**: slices of one output tile whose partial sums accumulate into C (`Params`
  gained `ka`, the row stride of A, and `accumulate`; the first slice stores, so stale output is
  never added to). K-split results are equal to rounding, not bit-identical: max error relative to
  sum|a*b| (vs an f64 reference) is asserted <= 1e-5 and measured 4e-9 to 7e-8, the same order as
  the unsplit kernel and usually lower, though not always (3x7x5 on macOS: 6.9e-8 vs 5.9e-8); see
  `k_split_matmul_matches_cpu_and_unsplit`. A tiled matmul whose smallest block (64x64x16 = 65,536
  padded MACs) can't fit uses the naive kernel (`GpuPlan::tiled_fallbacks`). An op that can't fit
  even one minimal dispatch (64 elements, or an 8x8x1 block) is rejected with `CapacityExceeded`.
  B must still fit one binding window.
- *Watchdog.* With GPU timing, every timed tick slice and every timed frame of a capped plan is
  checked. Timestamps are per compute pass, so the pass time is attributed to its dispatches in
  proportion to their estimates: exact for a one-dispatch slice (`tick(Duration::ZERO)`), an
  approximation otherwise. A dispatch over the cap is counted (`cap_overruns`,
  `worst_dispatch_ns`, also in `TickReport`) and raises that kernel's conservative rate to the
  attributed rate (time beyond the measured overhead, at least a quarter of it) x 1.5, so later
  `prepare_capped` calls cut finer and `plan_within_cap` reports existing plans that no longer
  fit. It never re-slices a plan by itself (that would allocate); re-prepare outside the frame
  loop. The watchdog's tick path allocates nothing (`tests/tick_alloc.rs`).
- *Honest limits.* This is an estimate-based bound, not preemption: a dispatch that runs slower
  than estimated (contention, clock changes, a cold cache, a bad calibration) runs to completion,
  and the watchdog only reacts afterwards. Without `TIMESTAMP_QUERY` (e.g. Apple paravirtual
  Metal) there is no measurement and no watchdog; the uncalibrated prior x 1.5 is the only bound.
  The overhead is the fastest of a few samples, not a worst case. `set_tick_cost_model` can seed a
  saved calibration, including the overhead.

## Row ops: ReLU, softmax, reductions (C ABI 6)

`Graph::relu`, `softmax` (last axis), `sum_last` / `max_last` (`[.., n] -> [.., 1]`) and
`sum_all` / `max_all` (`-> [1]`), or `Graph::unary(op, x)`. In C: `ekt_graph_unary(g,
EKT_OP_RELU | EKT_OP_SOFTMAX | EKT_OP_SUM_LAST | EKT_OP_MAX_LAST | EKT_OP_SUM_ALL |
EKT_OP_MAX_ALL, x, &out)`; `ekt_graph_op` keeps the two-operand ops and rejects these with
`EKT_STATUS_INVALID_ARGUMENT`. The helper process accepts them unchanged (unary nodes travel
with `b == a`).

- *Kernels.* `relu_main` is element-wise. `reduce_main` runs one 64-lane workgroup per row
  (strided loads, then a shared-memory tree in `var<workgroup>`); loop bounds and barriers depend
  only on uniforms. Softmax is three passes over the same rows: row max, then
  `sum(exp(x - max))`, then `exp(x - max) / sum` element-wise (`softmax_norm_main`), so large
  inputs don't overflow. Max/sum per row live in plan scratch (2 floats per row, one region after
  all values, reused by every node), so nothing new is allocated.
- *Splitting.* Row ops are cut by rows and, for long rows, by columns: the first column slice
  stores its partial, later slices combine (add or max) into it. Full reductions over more than
  4096 elements run in two stages: g-wide partial rows (g = max(1024, sqrt(n) rounded up to 64);
  the last row may be short), then one reduction of the partials. All cutting happens in
  `prepare*`. Every dispatch respects the binding window, `max_elementwise_elems` (in units of
  rows x columns rounded up to 64) and the per-dispatch cap; a dispatch is never smaller than 64
  units, so a cap below that is `CapacityExceeded`.
- *NaN and -inf.* ReLU is `x < 0 ? 0 : x`: NaN and -0.0 pass through. Sums propagate NaN and
  infinities as IEEE does. GPU `max` with a NaN operand is backend-defined in WGSL (lavapipe
  ignores the NaN: `max([1, NaN, 3, 2]) = 3`); the CPU reference uses `f32::max` (same result
  there), folded from the row's first element, so an all-NaN row gives NaN. Softmax: `-inf`
  entries give exactly 0; a row containing NaN, or all `-inf`, gives all NaN. Measured on
  lavapipe in `softmax_neg_inf_and_nan_behaviour` (GPU and CPU agree there); other backends may
  differ for NaN inputs to `max`.
- *Accuracy.* GPU sums are tree-ordered in f32; the CPU reference sums in f64. Results are not
  bit-identical to the CPU, nor between differently sliced plans; tests use a relative tolerance.
- *Tests.* `crates/ekit-core/tests/row_ops.rs`: 42 shapes (from `[1]` to `[1, 1000000]`,
  `[4096, 3]`, rank 3) against the CPU, sliced/capped/budgeted plans, NaN/-inf, no GPU objects
  created after init, and cost-model calibration. On lavapipe the row-op rates calibrate to about
  3 ns/unit; a 256x1024 softmax + sum_all frame measured 1.3-2.0 ms.
- *Limits.* Rows shorter than 64 waste lanes (one workgroup per row). Softmax always takes three
  passes. The new cost seeds have not been validated on WARP; they are cautious guesses until
  calibrated.

## Optional helper process (`ekit-remote`, C ABI 5)

In-process mode is unchanged and remains the default. Optionally the engine runs in a separate
`ekt-host` process so a GPU driver crash, a panic or a hang in the engine cannot take the game
down. Rust: `ekit_remote::RemoteEngine`; C: `ekt_remote_*` (example
`crates/ekit-ffi/examples/c/remote_loop.c`).

- *IPC.* One file-backed shared mapping (`memmap2::MmapRaw`, same code on Linux, macOS and
  Windows), sized once at start-up: a 4 KiB header of atomics, a request and a response region
  (`ctrl_bytes`, default 1 MiB each) and a tensor region (`data_bytes`, default 16 MiB) holding
  the inputs and outputs of the one job in flight. Control messages go through the same mapping:
  the client writes a payload and bumps `req_seq` (Release); the host answers and sets
  `resp_seq` (Release). No socket or pipe is needed for data; the host's stdin pipe is only a
  lifeline (EOF = the game is gone, the host exits and deletes the file).
- *Security.* The file is created with `create_new` (never opens a pre-planted file) in the
  per-user temp directory, mode `0600` on Unix; on Windows `%TEMP%` is per-user (ACL: the user,
  SYSTEM, administrators). Each side treats the other as untrusted: lengths and offsets are copied
  out of the header once and bounds-checked against the local layout, payloads are copied out
  before parsing, every graph is rebuilt through the normal shape-checking `Graph` builder with
  bounded counts, and no Rust reference points into the payload/data regions (raw copies only).
  Malformed input yields a protocol error, never UB (`tests/remote.rs`, fuzz tests in `proto`).
- *Lifecycle.* `RemoteEngine::spawn` / `ekt_remote_create` creates the mapping, starts
  `ekt-host` with `std::process::Command` (path: option, `$EKT_HOST_PATH`, or next to the
  executable) and waits (bounded) for its engine. `prepare`, `destroy_plan` and `respawn` are
  init-time calls bounded by timeouts. `submit` / `poll` / `read` / `check` never wait for the
  host, allocate nothing on success (`tests/remote_alloc.rs`) and handle one job at a time. The
  host runs the job with `submit_budgeted` + `tick(tick_budget)`, so the dispatch cap applies as
  in-process. Dropping the client asks the host to exit, kills and reaps it, and deletes the file.
- *Crash detection.* Every client call checks `Child::try_wait` (exit, crash, panic, abort,
  kill) and the host's heartbeat counter (bumped every host loop iteration); no movement for
  `heartbeat_timeout` (default 3 s) means a hang, and the host is killed. The result is
  `HostLost` / `EKT_STATUS_HOST_LOST` from then on.
- *Respawn.* `respawn` / `ekt_remote_respawn` starts a new host on the same mapping and re-sends
  every plan's stored graph, so plan ids stay valid; tickets from before return
  `InvalidTicket`.
- *The whole pulse through the host (protocol 5, C ABI 8).* Not only the GPU engine: the CPU
  thinker runs in `ekt-host` too, and with it everything a strategy game's daily pulse needs, so
  a mod whose engine forbids libraries from spawning threads or doing heavy work in its tick can
  put the whole thing in the helper.
  - *Threads.* `RemoteBrainOptions::threads` / `threads` of `ekt_remote_brain_load_file` give the
    host's thinker worker threads (`0` = one per core of the host machine); the game process
    spawns none. Same ids, scores and traces as one thread. `brain_threads` /
    `ekt_remote_brain_threads` says how many the host got.
  - *Life.* `life_create` / `ekt_remote_life_create` makes a resident table in the host;
    `think_life` / `ekt_remote_think_cpu_life` runs `think_batch_life` there;
    `life_push_event`, `life_clear`, `life_info` are one small request each. The table is its
    own slot, not tied to a brain slot, so a hot-swapped brain keeps thinking against the same
    residents. After a host loss, `respawn` re-creates the table empty: residents start with no
    goal and no memory (the goal clock picks new ones on the next pulse). A game that must not
    lose goals to a host crash keeps them in-process.
  - *Budget filler.* `think_budget` / `ekt_remote_think_budget` walks a `CrowdCursor` /
    `EktCrowd` over the population in chunks of at most `max_batch`, each chunk one `think`.
    The time it measures is the game's: the round trips included. Fixed-rows mode decides the
    same NPCs with the same decisions as in-process; `apply_budget` / `ekt_budget_apply` is the
    in-process one.
  - *Hot-swap.* `RemoteSlots` / `ekt_remote_slots_*` keep a local `BrainSlots` for the stage
    check (compatibility, held-out replay) and a second host brain slot for the staged pair;
    `flip` sends nothing. A respawn re-loads both slots.
  - *The GPU thinker in the host (protocol 7).* `RemoteBrainOptions::gpu_rows` /
    `gpu_rows` of `ekt_remote_brain_load_file` prepare a `GpuThinker` for the slot in the host, and
    `think_gpu` / `ekt_remote_think_gpu` run the brain's layers on the helper's GPU with the
    CPU thinker's decision on the logits: the same three ids, `used_gpu = 1`. The helper owns
    the GPU, so a game whose engine forbids a library from touching the GPU still gets it.
    Refused with `Busy` while a GPU job is in flight, like `think`; not with life (goals stay
    on the CPU path).
  - *No GPU needed (protocol 7).* `RemoteOptions::gpu` / `EktRemoteOptions.gpu_mode`:
    `Required` (the default, as before), `Optional` (use a GPU if the machine has one) or `Off`
    (never touch it). Without a GPU the helper serves the CPU thinker, life, hot-swap and the
    budget filler; plans, jobs and GPU brains answer `NO_ADAPTER`; `has_gpu` /
    `ekt_remote_has_gpu` says which. A server or a build machine with no adapter runs the daily
    pulse in the helper all the same.
  - *Already there.* Squads (`Squads::apply`), replay logs (`ReplayLog::record`) and training
    logs work on the decisions and candidates the game holds, so they need no wire change.
  - *Proof.* `crates/ekit-remote/tests/remote.rs::pulse_through_the_host_matches_in_process`
    runs six life pulses, a threaded brain, five fixed-rows budget frames with squads and
    replay, a hot-swap and a host loss against the in-process functions: every id, score bit,
    trace and replay file is identical. `remote_alloc.rs` shows the per-pulse calls (life think,
    events, both budget modes, the flip) allocate nothing. `remote_loop.c` does the same from C
    on Linux, macOS and Windows in CI.
- *Limits.* GPU contention with the game is unchanged (it is the same GPU); a GPU device loss or
  driver reset can still affect the whole system, not just the host. A remote job costs two
  shared-memory copies plus the host's polling latency (idle sleep 200 us). A peer that truncates
  the shared file can make the other side fault on access (SIGBUS); only a same-user process can
  do that. Hosts are not sandboxed beyond running as the same user.

## C ABI 1 (the 1.0 freeze)

**Stable vs experimental.** Every function in `ekt.h` keeps its signature
while the ABI is 1, but only the CPU decision core is promoted for
production: brains and adapters (`ekt_brain_*`, `ekt_adapter_*`), the CPU
thinker and crowds (`ekt_thinker_*`, `ekt_crowd_*`, `ekt_budget_*`,
`ekt_decisions_apply`), life (`ekt_life_*`), squads, shares, hot-swap slots,
replay and training logs. The GPU tensor engine (`ekt_engine_*`,
`ekt_graph_*`, `ekt_plan_*`, tickets), the GPU thinker and the helper process
(`ekt_remote_*`) are **experimental**: they work and are tested, but their
behaviour may still change between releases.

**What the determinism promise covers.** Bit-identical decisions hold for
the CPU thinker with the same inputs, including threads and every
`think_*` CPU call. They do not cover the time-budgeted crowd filler (which
NPCs fit in a frame depends on the machine's speed; use fixed rows, not a
time budget, for lockstep) or the GPU paths (float sums may differ by
driver). `ekt_brain_build_graph` (GPU) ignores `consider`, per-verb switch,
timing, target and `remember` lines.

`EKT_ABI_VERSION` is **1**: the interface is frozen. No struct in `ekt.h`
changes size and no function changes signature while it is 1. New
functions, and new meanings for reserved words (0 = the old behaviour), keep
it at 1; only a breaking change would make it 2. Pre-release builds counted
from 1 to 13 before the reset (none was released); the history notes below
keep those numbers.

- **Room to grow.** Every struct a game fills ends in reserved words that
  must be 0 (`EktNpcCandidates.reserved[1]`, `reserved_tail[4]` on
  `EktRingConfig`, `EktEngineOptions`, `EktSliceOptions`,
  `EktRemoteOptions`); every report the library fills ends in reserved
  words it writes as 0 (`reserved_tail[8]` on the reports,
  `reserved_tail[1]` on `EktTraceEntry`; modes took the rest, see Modes).
  A later version gives a reserved word a meaning, with 0 meaning the old
  behaviour. A non-zero input word is refused (`EKT_STATUS_INVALID_ARGUMENT` for options; for a candidate
  row, the row fails and keeps its last decision; for a ticket,
  `EKT_STATUS_INVALID_TICKET`), so a game built against a later header is
  never silently misread.
- **Start from the defaults.** Fill option structs with their `*_default`
  function (`ekt_engine_options_default` is new) or `= {0}` / `memset`, then
  set the fields you need. Setting fields one by one on an uninitialised
  struct now fails, which is the point.
- **One enum width.** `EktStatus` has a never-returned
  `EKT_STATUS_RESERVED_MAX = 0x7fffffff`, so it is 32 bits on every
  compiler; treat a code you do not know as an error.
- **Conventions in the header.** Return values, last-error rules, handle
  lifetime, threads (a brain or adapter may be shared across threads; other
  handles are used by one thread at a time) and ownership are at the top
  of `ekt.h`.
- **Boolean outputs are `uint32_t`** (0 or 1) everywhere; the ticket and
  remote poll flags were `int32_t`.
- `EktDecision` (5 words, in every hot array) is frozen as it is.
- **One way to do each thing.** `ekt_engine_create(config,
  options, &engine)` (was also `_with_options`), `ekt_plan_create(engine,
  graph, slice_or_NULL, cap_ns, &plan)` with the same rule as
  `ekt_remote_plan_create` (was also `_sliced` and `_capped`),
  `ekt_thinker_create(brain, max_batch, max_trace, threads, &thinker)` (was
  also `_threaded`), and `ekt_remote_brain_load_file(..., threads, gpu_rows,
  &brain)` (was also `_threaded` and `_gpu`). `ekt_remote_brain_unload` is
  `ekt_remote_brain_destroy`, like the plan and life ones.
- **Everything that can fail returns a status.** `ekt_thinker_threads`,
  `ekt_thinker_gpu_cutoff_rows` and `ekt_squads_leader_of` answer through an
  out-parameter (a NULL handle or an out-of-range NPC is an error, not a
  look-alike value); `ekt_remote_slots_destroy` returns the host's unload
  error. Text inputs are `const char *` everywhere.

## Brain file and CPU thinker

One text file per NPC role. It is a readable utility, not a weight matrix:
each action's score is `bias + sum(feature * weight)`, and features not
listed under an action weigh 0. `examples/sample_role.brain`:

```text
confidence_threshold = 0.30
switch_cost = 1.5
safe_action = hold_cover
survive_action = flee
features = hp_ratio, ammo_ratio, cover_dist, threat_level, goal_progress

action advance
  feature hp_ratio 1.0
  feature ammo_ratio 2.0
  feature threat_level -1.0
  feature goal_progress 2.0
```

- **Response curves.** A feature line may end with `curve <kind> <params>`
  to reshape the value before it is weighed, so a role can say "fear kicks in
  above 0.7 and saturates" instead of growing linearly forever:

  ```text
  action flee
    feature threat_level 8.0 curve logistic mid=0.7 k=8
    feature hp_ratio -2.0 curve clamp lo=0 hi=1
    feature ammo_ratio 1.0 curve step at=0.2
    feature cover_dist 1.0 curve points 0:0 2:0.2 6:1
  ```

  `clamp` holds the value between `lo` and `hi`; `step` is `1` at or above
  `at`, else `0`; `logistic` is `1 / (1 + exp(-k (x - mid)))`; `points` is
  piecewise linear through up to 8 `x:y` points with increasing `x`, flat
  outside them. The same feature may appear plain and curved under one
  action, and a curve works on style override lines and in goal blocks.
  Inside the brain every distinct `(feature, curve)` pair is one extra input
  column after the game's features (`Brain::input_count()`; at most 64
  curves): the thinker fills those columns itself, so the game's rows and
  adapter are unchanged, scoring stays one matrix multiply on the CPU, GPU
  and host paths, and a brain without curves scores bit for bit as before.
  Traces name the game's feature, never the internal column. A hot-swap may
  add or drop curves (the thinker's rows are sized for the maximum); a
  `GpuThinker` is built for one input width and refuses a brain with another
  (`ShapeMismatch`), so create a new one after such a swap. Brain format 8.
- **Per-NPC parameters (`times`).** A feature line may end with
  `times <feature>`, after any curve: the (curved) value is multiplied by
  another feature before it is weighed. Make that feature a per-NPC
  parameter the game sends on every row (a column from its character sheet,
  or an adapter `map` with a `default=`), and one brain file plays every
  personality:

  ```text
  features = threat_level, hp_ratio, bravery, caution
  action attack
    feature threat_level 2.0 times bravery
  action flee
    feature threat_level 3.0 curve logistic mid=0.5 k=10 times caution
  ```

  A parameter of `0` turns its term off and `1` gives the file's plain
  weight. Each distinct `(feature, curve, times)` is one derived column (it
  counts toward the 64), so scoring stays one matrix multiply, training
  learns its weight like any other, and `ekt_explain_row` lists it under the
  feature it reads. A missing (NaN) parameter fails that row only. See
  `examples/roles/guard_params.brain`. Brain format 13.
- **Consider gates (vetoes).** A `consider <feature> curve <kind> ...` line
  inside an action multiplies that verb's chance by the curve's value
  (clamped to 0..1) after softmax, then the row is renormalised. A value of 0
  is a veto: the verb is treated as not legal for that row, so it can never
  win, not even through `safe_action`. Several considers on one action
  multiply. This is the classic "infinite axis" rule a designer reaches for
  when a weight cannot say "never charge with no ammo":

  ```text
  action advance
    feature goal_progress 2.0
    consider ammo_ratio curve points 0:0 0.4:1    # no ammo: never; full chance from 40%
    consider hp_ratio curve step at=0.25          # under a quarter health: never
  ```

  A gate of exactly 1 changes nothing, bit for bit. At most 256 considers.
- **Bounded scoring (`scoring = considerations`, brain format 14).** By
  default a verb's score is `bias + sum(weight * feature)` fed to a softmax:
  weights are unbounded and relative, so raising one verb's weight lowers
  every other verb's chance, and tuning a role feels like tuning a neural
  net. `scoring = considerations` (in the header; `scoring = utility` is the
  default and scores bit for bit as before) switches a brain to the
  "infinite axis" style of utility AI: each action is a product of answers
  to questions, each between 0 and 1.

  ```text
  scoring = considerations
  temperature = 0                  # 0: the best score wins (the default)

  action advance
    consider hp_ratio curve points 0:0 0.3:0.4 0.8:1     # healthy enough?
    consider ammo_ratio curve points 0:0 0.2:0.5 0.5:1   # armed? (0 ammo: never)
    target distance curve points 1:1 10:0.3              # how near is the enemy?

  action flee
    weight 1.5                                           # an emergency outranks a routine
    consider hp_ratio curve points 0:1 0.25:0.8 0.5:0
  ```

  Each `consider` line (and each `target <feature> curve ...` line, which
  in this mode has no weight) is a *consideration*: its curve's output,
  clamped to 0..1 (non-finite counts as 0). An action's score is

  ```text
  score = weight * f(c1) * f(c2) * ... * f(cn)
  f(c)  = c + (1 - c) * (1 - 1/n) * c        # n = the action's considerations
  ```

  `f` is Dave Mark's compensation factor: without it an action that asks
  more questions would always lose, since every answer below 1 shrinks the
  product (two answers of 0.5 give 0.39 instead of 0.25; with one
  consideration `f(c) = c`; 0 stays 0 and 1 stays 1). `weight <n>` (default
  1, 0 or more) is the action's priority. A worked example, the advance
  above at hp 0.8, ammo 0.35, nearest enemy at 2 m (n = 3, so `1 - 1/n` is
  0.667): the answers are 1, 0.75 and 0.92; compensated 1, 0.875 and 0.97;
  score `1 * 1 * 0.875 * 0.97 = 0.85`. flee at hp 0.8 answers 0: score 0.
  Changing flee's `weight` or curves changes flee's score only; advance
  still scores 0.85.

  The rest of the language keeps its meaning:
  * The best score wins (the lowest action id on ties). `temperature = T`
    above 0 makes the engine's probabilities a softmax of `score / T`
    (through the engine's own `exp`): they drive `variety` and the score
    bars; the best verb is still the one with the highest score.
  * The decision's `score` is the chosen verb's score, and
    `confidence_threshold` reads it: if the winner scores under the
    threshold, the supervisor plays `safe_action` ("nothing makes sense
    here"). Legal lists, interrupts and `survive_action`, `min_commit` and
    `cooldown` work as before.
  * A verb that scores exactly 0 (a consideration of 0, or `weight 0`) is
    vetoed for the row, as a `consider` gate is in utility mode: not even
    the supervisor plays it.
  * Target lines multiply in: each legal target gets the product of the
    verb's target considerations, and the verb aims at the target with the
    highest score. A verb without target lines aims at the game's best
    `target_score`, which does not change its score. With no legal target a
    verb's target lines are skipped.
  * `switch_cost`, `keep_bonus`, goal `advance` / `plan_bonus` and
    `remember` weights are *added* to the bounded score, so keep them small
    (0.05 to 0.3).
  * A style changes weights only: `style aggressive` / `advance weight 1.3`.
  * `feature` and `bias` lines are refused inside actions (goals keep them),
    `weight` and `temperature` are refused in a utility brain, and
    `ekt_explain_row` lists each verb's considerations as its terms (the
    response, the compensated factor and the product; see
    `EktExplainTerm`). Brains in format 13 and older load as utility
    brains. `examples/considerations_soldier.brain` is the sample rifleman
    in this mode, with its own golden replay.

  *Which mode?* Pick `considerations` when designers tune the role by hand
  and want each number to mean something on its own ("flee is worth 1.5
  when it fully makes sense", "advancing with 20% ammo is half as good"),
  when many actions grow over time, or when hard rules ("never with no
  ammo") are most of the logic. Keep `utility` when verbs trade off against
  each other by degree (a linear "health vs threat" balance), when the
  weights come from training (`ekt_train`; a considerations brain has no
  weights to train), or for brains that already ship.
- **Per-verb commitment.** Inside an action, `switch_cost <n>` replaces the
  global `switch_cost` for switching *to* that verb (so `flee` can be cheap
  to start while `reload` is expensive), and `keep_bonus <n>` adds to the
  verb while it is the NPC's `last_verb_id` (so a started `heal` is
  finished). Both are 0 or more.
- **Commitment timing (C ABI 10).** Inside an action, `min_commit <pulses>`
  keeps an NPC on that verb until it has run that long (every other verb is
  illegal for the row meanwhile), and `cooldown <pulses>` keeps the verb out
  for that long after the NPC left it, unless it is the only legal verb.
  Neither applies while the interrupt flag is up. They read the game's verb
  clock, two `EktNpcCandidates` fields: `verb_age_pulses` (pulses on
  `last_verb_id`, `0` the pulse it started) and `prev_verb_id` (the verb
  before it, `EKT_NO_ID` if none). A brain without these lines ignores both
  fields, so a game that does not track them loses nothing:

  ```text
  action reload
    min_commit 3        # a reload is never cut short
  action charge
    cooldown 10         # no charge again within 10 pulses of the last one
  ```

  Whole pulses, 0 to 1,000,000.
- **Modes: alert levels and other states (brain format 15).** A stealth
  guard is not one utility function: unaware it patrols, suspicious it
  looks around, searching it sweeps the area, alert it fights, and when it
  gives up it walks back to its post. `modes = ...` in the header names
  such states (the first is where every NPC starts), `transition` lines
  say when an NPC moves between them, and a `mode <name>` block says what
  changes while it is in one. `examples/stealth_guard_modes.brain`:

  ```text
  modes = unaware, suspicious, searching, alert, giving_up

  transition * -> alert when interrupt
  transition unaware -> alert when seen > 0.7
  transition unaware -> suspicious when noise > 0.3
  transition suspicious -> alert when seen > 0.5
  transition suspicious -> searching when noise > 0.6 after 3 pulses
  transition suspicious -> unaware when noise < 0.1 after 6 pulses
  transition searching -> alert when seen > 0.4
  transition searching -> giving_up when noise < 0.1 and seen < 0.1 after 12 pulses
  transition alert -> searching when seen < 0.1 and not interrupt after 8 pulses
  transition giving_up -> suspicious when noise > 0.5
  transition giving_up -> unaware after 5 pulses

  mode unaware
    legal patrol idle_look
  mode suspicious
    legal idle_look investigate call_out
    bias investigate 0.5
  mode alert
    legal chase shoot take_cover call_out flee
    style aggressive
    bias call_out 0.5
    min_stay 6
  ```

  *Per mode* (all optional; a mode without a block changes nothing):
  `legal <verbs...>` narrows the game's legal list (a verb must be in
  both), `style <name>` scores the row with that style (the brain's
  `interrupt_style` still wins while the interrupt flag is up), `bias
  <verb> <n>` adds `n` to that verb's score (under `scoring =
  considerations` it is added to the bounded score, like `keep_bonus`), and
  `min_stay <pulses>` keeps the NPC in the mode that long.

  *Transitions*: `transition <from|*> -> <to> [when <cond> [and <cond>]...]
  [after <n> pulses]`. A condition is `<feature> <op> <number>` (`<`,
  `<=`, `>`, `>=` on one of the game's features after the adapter; a
  missing or NaN value is never true), `interrupt` or `not interrupt`.
  `*` means any other mode. Once per pulse, before scoring, the
  transitions are tried **in file order** and the **first** that applies
  fires (never two in one pulse): its `from` is the NPC's mode (or `*`),
  every condition holds, the NPC has been in the mode at least `after`
  pulses, and the mode's `min_stay` has run out. A transition with an
  `interrupt` condition ignores `min_stay`, so an emergency always gets
  through. Hysteresis comes from different thresholds (suspicious above
  0.3, calm again only below 0.1) and from `after` on the way back down,
  so a guard on the edge does not flicker; `min_stay` holds every
  non-interrupt way out, escalation included, so prefer `after` on the
  calming transitions and keep `min_stay` for "once alert, stay alert".
  Mode age counts pulses in the mode, so "not seen for 8 pulses" is
  `after 8 pulses` only when nothing else moved the NPC; send a
  `time_since_seen` feature when it must be exact. Then the row is scored
  in its new mode, with either scoring.

  *Where the state lives.* The game keeps each NPC's mode, the way it keeps
  the verb clock: two `EktNpcCandidates` words that were reserved,
  `mode_id` (0 = the initial mode) and `mode_age_pulses` (pulses decided in
  that mode). After every think call, `ekt_thinker_modes(thinker, out,
  max_rows, &n)` (Rust: `CpuThinker::row_modes`) gives one `EktModeState`
  per row: the new `mode_id` and `mode_age_pulses` (send both back next
  pulse), the mode it came from and the transition that fired (counted
  from 1 in file order, 0 = none). One mechanism for every call: plain
  (`ekt_thinker_think_cpu`, what the engine plugins use, no resident table
  needed), life, compact (`EktCompactRow.mode_id` / `mode_age_pulses`),
  threads and the GPU profile (a mode with a `style` line is CPU-only
  there). A zeroed row is a fresh NPC in the initial mode, so a game that
  never heard of modes sends zeros and nothing changes; a brain without
  modes needs both words 0, and a mode the brain lacks fails that row
  (it keeps its decision and its mode). Rows whose features fail keep
  their state; a row with nothing legal still takes its transition.
  Not yet: per-row modes after `ekt_thinker_think_budget` (its frame spans
  several calls: `ekt_thinker_modes` reports 0 rows, so decide a mode
  brain with plain calls) and through `ekit-remote` (the host reads the
  mode words, but neither returns the new mode nor the trace's mode
  fields).

  *Seeing it.* Each `EktTraceEntry` carries `mode_id`, `mode_from_id` and
  `mode_transition`; `EktExplainReport` the same plus `mode_age_pulses`,
  each verb's `mode_term` (its bias in the mode) and `legal` narrowed by the
  mode; `ekt_explain_mode` writes why, one line per transition out of the
  row's mode (`transition 5 (line 108) -> searching: fired; noise = 0.8 >
  0.6 yes`, `held: min_stay 6 of alert`, `waiting: after 6 pulses`,
  `conditions not met`). `EKT_NAME_MODE` names modes,
  `ekt_brain_mode_id` looks one up. `ekt_replay_record_modes` records each
  row's mode too (replay format 6; files without them, and format 5 and
  older, still load), so `ekt_replay_check_file` re-decides modes bit for
  bit; CI re-decides a recorded squad of guards
  (`tests/golden/battle-modes.ekreplay`) on every platform. A hot-swap
  keeps mode names and order (rows hold mode ids); transitions and mode
  blocks may change. Up to 32 modes, 256 transitions, 8 conditions each.
  Lint: `unreachable-mode`, `mode-no-legal`, `mode-no-exit`,
  `min-stay-exit`, `mode-condition-range` (with declared ranges) and
  `idle-mode-bias`. A wrong name in a transition (mode, feature) is a
  load error with its line, not a lint.
- **Memory the brain reads (life path).** The game already pushes events
  into each resident's memory (`ekt_life_push_event`, last 8 kept). A brain
  can now name them and react: `events = was_shot, heard_noise, ally_died`
  in the header (ids in that order; `ekt_brain_event_id` looks one up), and
  `remember <event> <weight> [fade]` inside an action adds the weight while
  the event is among the resident's last 8. With `fade` the weight shrinks
  as newer events arrive (`1` for the newest, `1/8` for the oldest), so a
  soldier shot a moment ago is jumpier than one shot long ago:

  ```text
  events = was_shot, heard_noise, ally_died
  action flee
    remember was_shot 3.0 fade
    remember ally_died 1.5
  action hold_cover
    remember heard_noise 1.0 fade
  ```

  Read by `ekt_thinker_think_life` only (the table holds the memory); a plain
  `ekt_thinker_think_cpu` call ignores these lines. Up to 64 events and 256
  `remember` lines. Brain format 11.
- **Curves on target lines.** `target <name> <weight> curve <kind> ...`
  reshapes a target feature before it is weighed, so "threat above 1 does
  not matter more" is `target threat -1.0 curve clamp lo=0 hi=1`. Action
  target lines only (a goal's target line stays plain). Brain format 10;
  format-9 binaries still load (and format 10 under format 11).
- **Names.** `ekt_brain_name_count(brain, EKT_NAME_VERB, &n)` and
  `ekt_brain_name(brain, EKT_NAME_VERB, action_id, buf, len, &out_len)` list a
  brain's verbs, features, styles, target features, events, goals or input
  columns (`EKT_NAME_*`) by index, so a binding can show `flank` for a
  decision's `action_id` and build its menus from the brain itself.

- **Lint.** `ekt_brain_lint` (Rust: `ekit_core::lint::lint`) lists what
  loads fine but may not do what it looks like, one `code: message` line
  each: `life-only` (`remember` lines and `goal` blocks, which a plain
  `ekt_thinker_think_cpu` call ignores; only `ekt_thinker_think_life` reads
  them), `unread-feature` / `unread-target-feature` (declared, but no line
  weighs it), `unused-event` (no `remember` line uses it). It never refuses a
  brain; call it once at load and log what it says. A message about a line
  starts with it, like a load error (`line 12: ...`, or
  `line 3 (base.brain line 12): ...` for an included file).

  **Declared ranges** make it check what the numbers mean. In the header,
  after `features =` / `target_features =`:

  ```text
  range hp_ratio 0 1           # what the game sends for this feature
  range cover_dist 0 6
  target_range distance 0 50
  ```

  They change no decision (and are kept by the text form only; a binary
  brain has none). With them the lint also reports:
  * `never-legal`: a verb vetoed in every situation (a `consider` curve that
    is 0 over the whole range; under considerations, `weight 0` in every
    style). Not even the supervisor can play it.
  * `never-wins`: a verb whose best score over the ranges is below another
    verb's worst in every style, so it loses whenever both are legal (with
    `variety = N`, below N others). Goal, memory and switch terms are
    counted at their extremes; `safe_action` and `survive_action` are
    exempt.
  * `curve-range`: a curve set outside its feature's range: `step` always 0
    or 1, a `logistic` midpoint outside, a `clamp` that clamps nothing,
    `points` breakpoints the feature never reaches, a constant curve.
  * `saturating-weights` (utility): a verb whose score spans more than 20
    over the ranges; past a gap of about 10 the softmax gives one verb
    ~100%, so `confidence_threshold`, `variety` and the score bars stop
    telling verbs apart.

  And without ranges: `idle-style` (a style, or a line of it, that sets the
  default's value), `twin-actions` (two verbs with identical lines: they
  split one verb's probability, or under considerations the later never
  wins) and `idle-variety` (`variety` under considerations with
  `temperature = 0`). A feature without a range may take any value, except
  where a curve bounds it, so the checks only conclude what is certain.
  With modes: `unreachable-mode`, `mode-no-legal` (every verb a mode allows
  is `never-legal`), `mode-no-exit`, `min-stay-exit` (a `min_stay` only
  interrupt transitions leave, or longer than an exit's `after`),
  `mode-condition-range` and `idle-mode-bias` (see Modes).
- **Checker.** `ekt_brain_check_file` / `ekt_adapter_check_file` return
  `EKT_STATUS_INVALID_ARGUMENT` and leave a plain message in
  `ekt_last_error_message`, for example `brain line 29: unknown feature 'mana'`.
  An unlabeled `weights = [...]` block and a binary blob on the file path are
  refused. A text brain compiles to one linear layer, so the same file builds
  the GPU graph (`ekt_brain_build_graph`). The graph path takes only features
  and a dense mask: it does not apply `target_features`, `target` weights,
  `switch_cost`, `keep_bonus` or `consider` lines, so for those use the CPU thinker.
- **Adapter.** `examples/sample_role.adapter` maps game fields onto features
  (`map health -> hp_ratio scale=0.01 bias=0.0 default=1.0`). Send `NaN` for a
  missing field and its default is used. A row of the wrong length, or one
  containing an infinite value, fails that row only.
- **Compact rows.** `EktNpcCandidates` is fixed-size (32 target slots with
  their features, 8 waypoints, 64 legal verbs: 1,156 bytes) so a game can
  fill an array without allocating. Most NPCs nominate a few targets, so
  `ekt_thinker_think_compact` takes the batch as four flat arrays instead:
  one 96-byte `EktCompactRow` per NPC (the scalar fields, and where its runs
  start), then every row's `EktCompactTarget`s (24 bytes), `EktCompactWaypoint`s
  (8 bytes) and legal verbs back to back. An NPC with 3 targets, 2 waypoints
  and 6 legal verbs is 208 bytes; every listed target and waypoint is legal.
  It decides bit for bit as the same rows in full, with or without a life
  table (`life` NULL is the plain call). A run past its array or over its
  limit fails the call before anything is decided. The first compact call
  on a thinker allocates its expansion buffer once. Rust:
  `ekit_core::compact::expand` writes the full rows.
- **Decision.** `ekt_thinker_think_cpu` returns `verb_id`, `target_id` and
  `waypoint_id` per NPC. Each NPC's row carries its legal list
  (`legal_verbs`, `legal_count`, brain ids from `ekt_brain_verb_id`);
  `verb_id` is the index into that list (`action_id` is the brain's id), so a
  verb the game did not send cannot come back. The game nominates up to 32
  targets (each with up to 4 `target_features`) and 8 waypoints, and allows
  up to 64 verbs per NPC (C ABI 11; it was 8 targets and 16 verbs). Every
  legal verb is scored against every legal target (`target <feature>
  <weight>` lines), and each verb aims at its own best target; only the set
  bits of `target_mask` are visited, so a row with 3 targets costs what it
  did. The row struct is 1,140 bytes (was 372). Replay format 4 and
  training format 2 store the wider rows; older files are widened on read,
  and CI re-decides an ABI 10 golden battle widened this way.
- **Supervisor (CPU rules).** A verb that is not in the legal list (or that
  a consider vetoed) never wins. A winner under `confidence_threshold`
  (measured among the legal verbs) becomes `safe_action` if that verb is
  legal. An interrupt forces `survive_action`; if the game made survive
  illegal it falls back to `safe_action`, and only if both are illegal to the
  best legal verb. The supervisor's own verbs need only be legal: forced with
  no target nominated, they come back with `target_id = EKT_NO_ID`.
  `switch_cost` is taken off every verb except `last_verb_id`. These rules
  are decision-math version 3.
- **No legal option.** A row with no legal verb keeps its last decision
  (`rows_no_legal`). A target or waypoint slot with nothing legal returns
  `EKT_NO_ID`.
- **Stale results.** The call takes the game's `state_version` and echoes it
  in the report. `ekt_decisions_apply` copies the result into the live
  decisions only while the versions still match; otherwise it returns
  `EKT_STATUS_STALE_STATE`.
- **Composition: 30 roles, not 30 copies.** `include base.brain` pastes
  another file's lines (path relative to the including file),
  `const AGGRO = 1.5` names a number used as `$AGGRO`, and
  `override action flank` changes an action declared earlier: a line with
  the same key (`bias`, `feature cover_dist`, `target threat`, `min_commit`,
  ...) replaces the old one, a new key is added.
  `examples/roles/sniper.brain` is the sample rifleman with three actions
  changed. Errors inside an included file name that file and line. Includes
  need a file on disk (`ekt_brain_load_file`); `const` and `override` also
  work on text.
- **Variety.** `variety = 3` in a brain picks among the 3 most likely legal
  verbs, weighted by probability, instead of always the best, so a squad
  does not move as one. It needs a non-zero `variety_seed` in the row
  (`EktNpcCandidates`): 0 keeps the best verb, so existing games are
  unchanged. The draw is a hash of the seed and the NPC id, exact on every
  machine; send a seed that changes per pulse (a hash of the match seed and
  the pulse) to vary, the recorded one to replay. The trace says
  `EKT_TRACE_REASON_VARIED` when it picked another verb than the best. The
  supervisor still applies: low confidence, interrupts and vetoes come first.
- **Explain a row.** `ekt_explain_row` (Rust: `ekit_core::explain::explain_row`)
  answers "why did this NPC do that?" for one row: per verb the bias, every
  feature or curve term (value x weight), the best target's term, the goal
  and `remember` terms (with a life table, which it does not change), the
  switch cost or keep bonus, the `consider` factor, any `min_commit` /
  `cooldown` veto, the logit they add up to and the engine's probability,
  plus the decision and the supervisor's reason. It runs the real CPU
  thinker on that row, so the probability and decision are exactly the
  engine's; the terms add up to the logit within float rounding. Works with
  any thinker setup (threads, life); one-layer (text) brains only. A tools
  call: it allocates. `examples/c/think_cpu.c` prints one.
- **Score bars.** `ekt_thinker_row_scores(thinker, row, out, max, &n)` gives
  every verb's softmax score behind a row of the last call (one-thread
  thinkers), so a trace viewer can draw why one verb won over the others; the
  decision's `score` is the chosen verb's share among the legal verbs.
- **Trace.** Sampled rows only, into a buffer sized at create. Each record
  names the feature that moved the score most against the runner-up
  (`EKT_NO_ID` when the action's bias decided) and the supervisor's reason.
- **Determinism, on every machine.** Same inputs give the same ids, scores
  and traces, bit for bit, on Windows, macOS and Linux, x86_64 and ARM. IEEE
  754 fixes `+ - * /`, `sqrt` and conversions exactly but not `exp`, so the
  decision path never calls the platform's `exp`: softmax and the logistic
  curve use the engine's own (`ekit_core::dmath::exp`, within 2 ulp, built
  from exact operations only). The promise is tested, not assumed:
  `crates/ekit-core/tests/golden.rs` holds a battle recorded once on Linux
  x86_64 (`tests/golden/battle.uaereplay`: every verb, every curve kind, two
  styles, interrupts, rows with nothing legal) and CI re-decides it on all
  three operating systems against one digest. Every replay file carries the
  decision-math version it was decided with (`DECISION_MATH_VERSION`, replay
  format 2 and later); a file from other math says so instead of silently
  failing to match. Replay format 3 (ABI 10) also records the verb clock;
  older files still load (format 1 as math version 1) and CI re-decides the
  last format-2 golden battle too (`tests/golden/battle-format2.uaereplay`). No GPU, no network,
  and no heap allocation per call (`crates/ekit-core/tests/thinker_alloc.rs`).
  The report carries the CPU time the call measured. What this buys a game:
  a replay from a player's PC reproduces on the developer's, lockstep
  multiplayer can run the AI on every client, and a recorded battle is a
  regression test.
- **Threads.** `ekt_thinker_create(brain, max_batch, max_trace,
  threads, &thinker)` splits each `ekt_thinker_think_cpu` batch over
  `threads` threads (`0` = one per core, at most 64). The extra threads are
  started once, at create, and park between calls: a think call wakes them and
  waits for them, but never starts a thread and never allocates. Batches under
  512 rows stay on the calling thread. Decisions, report and traces are bit for
  bit what one thread gives (`crates/ekit-core/tests/thinker_threads.rs`).
  `ekt_thinker_think_life` always runs on the calling thread. If the game
  forbids a library's own threads, pass `1` or keep `ekt_thinker_create`: no
  thread is started. On this 2-core test machine 2 threads cut ns/row by about
  40-45% at 8192 rows (`cargo run --release -p ekit-core --example think_bench`).

- **Frame budget (step 6).** `ekt_crowd_create(population, &crowd)` makes a
  round-robin cursor over a population of any size (no cap: the population is
  whatever the game sized its arrays for). Each frame
  `ekt_thinker_think_budget(thinker, brain, crowd, budget_ns, ...)` decides as
  many NPCs as fit in `budget_ns`, starting where the last frame stopped, and
  returns; NPCs it did not reach keep their last decision. The row cap adapts
  from measured time: an overrun shrinks the next frame's cap, an early finish
  raises it, and within a frame the filler stops before a chunk that would not
  fit. A frame always moves at least one NPC and splits its rows into thinker
  calls of at most `max_batch` (so worker threads apply).
  `ekt_budget_apply` copies only the frame's rows into the live table, and only
  at the frame's `state_version`. Several roles share one frame budget by
  subtracting each report's `spent_ns` before the next role's call.
  `ekt_crowd_set_fixed_rows(crowd, n)` decides exactly `n` NPCs per frame and
  ignores time, so a strategy game's daily pulse is repeatable (which NPCs a
  budgeted frame reaches depends on timing). No allocation per frame
  (`crates/ekit-core/tests/thinker_alloc.rs`); `crates/ekit-core/tests/crowd.rs`
  shows a round-robin walk deciding exactly what one big batch decides.

- **Priority and starvation (step 6, rules item).** `ekt_crowd_create_prioritized(population,
  max_rows, row_stride, &crowd)` replaces the round-robin walk: the game sets each NPC's
  priority (`ekt_crowd_set_priority` / `ekt_crowd_set_priorities`; camera, combat, quest, in
  its own units) and each frame the filler decides the rows with the highest `priority +
  starvation_boost * frames_since_think`, most important first. The age term
  (`ekt_crowd_set_starvation_boost`, default 1.0 per frame) guarantees the same near NPCs
  cannot eat every frame: a waiting NPC's score grows until it is reached, within about
  `(highest priority - its own) / boost` frames (priorities within ~2^24 boost units of each
  other); boost `0` is pure priority order. The chosen rows are gathered into a scratch
  sized at creation (no allocation per frame), their decisions scattered back, and the frame
  is applied with `ekt_budget_apply_rows` + `ekt_crowd_decided_rows` (the contiguous
  `ekt_budget_apply` refuses a priority frame: `first_row` is `UINT32_MAX`). Same priorities,
  same ages, same rows, so fixed-rows mode stays repeatable; ties break by lower index.
  `ekt_thinker_think_budget` and `ekt_remote_think_budget` take the cursor unchanged
  (`crates/ekit-core/tests/crowd.rs`: 100 NPCs, 10 per frame, 10 in the camera at priority 100:
  the camera owns 191 of 200 frames and the longest wait is 110 frames; the remote test shows
  the same rows and bits through the host).
- **Budget shares (step 6, rules item).** "Several brains share one tick budget. Combat brains
  get a larger share than ambient brains. The split is data." `ekt_shares_load_text("combat
  3\nambient 1")` (or `ekt_shares_create` from numbers) holds one weight per brain. Each frame:
  `ekt_shares_begin(frame_ns)`, then per brain in order `ekt_shares_slice` (its nanoseconds:
  its share of what is left, so time an early brain did not use flows to the later ones and an
  overrun shrinks their slices instead of the frame), that brain's `ekt_thinker_think_budget`
  with the slice, and `ekt_shares_spent` with the report's `spent_ns`; a slice of `0` means the
  frame is used up and the brain sits it out. `ekt_shares_report` says where the frame stands.
  Allocates at creation only (`crates/ekit-core/src/shares.rs`, `tests/crowd.rs`).
- **Measured GPU cutoff (step 6).** A fresh thinker's cutoff is "never":
  `ekt_thinker_gpu_cutoff_rows` reports `UINT32_MAX`, and no batch should go
  to the GPU until a measurement says so. At load, after `ekt_engine_warmup`,
  `ekt_engine_measure_cutoff(engine, brain, thinker, max_rows, runs,
  &report)` times batches of 64, 128, ... rows on both paths on this machine
  (CPU `think_cpu` against `ekt_thinker_think_gpu`, the GPU profile below;
  median of `runs`) and sets the thinker's cutoff to the smallest size from
  which the GPU stays ahead. The game then routes a batch of `n` rows to the
  GPU only when `n >=` the cutoff `ekt_thinker_gpu_cutoff_rows` reports. On a software
  adapter (lavapipe, WARP) the GPU never wins and the cutoff stays "never";
  that is the right answer there. `ekt_thinker_set_gpu_cutoff_rows` restores a
  saved value. `tick_loop.c` prints the measurement.
- **The GPU profile returns the same three ids (rules item).** Until now the
  GPU path scored verbs from the features alone and picked a verb from the
  scores: no target weights, no switch cost, no supervisor, no target or
  waypoint. `ekt_gpu_thinker_create(engine, brain, rows, &gt)` prepares the
  brain's layers as a GPU plan (load time), and `ekt_thinker_think_gpu(thinker,
  brain, engine, gt, ...)` takes `ekt_thinker_think_cpu`'s arguments: the layers
  run on the GPU (one pass per style present in the batch, rows gathered by
  style), and everything that decides runs on the CPU with the CPU thinker's
  own code (the adapter, the masks, the switch cost, the target terms, the
  softmax, the supervisor, the verb/target/waypoint pick, the trace), fed the
  GPU's logits (`CpuThinker::think_batch_with_logits`). So verb, target and
  waypoint are the CPU thinker's for every row whose two best verbs are not
  within the GPU's floating-point noise (the engine's known limit: GPU sums are
  not bit-identical); `used_gpu = 1` in the report. `crates/ekit-core/tests/gpu.rs`
  runs 5120 rows (two roles, styles, interrupts, failed and no-legal rows):
  0 rows differ. Life goals stay on the CPU path, as the rules say. Its own code
  allocates nothing per call; what remains is wgpu's per-submission bookkeeping,
  exactly what a plain run of the plan costs (`tests/tick_alloc.rs`: two passes,
  twice a plain run, nothing more). Hot-swap works on it unchanged: the GPU
  thinker uploads the live brain's weights every call, so a flipped pair is live
  on the next call (`tests/gpu.rs::gpu_thinker_follows_a_hot_swap`). Through
  `ekit-remote` as `think_gpu` / `ekt_remote_think_gpu` (the slot's GPU thinker,
  `gpu_rows` at load).
- **Squad followers (step 6).** `ekt_squads_create(population, &squads)` and
  `ekt_squads_set_leader(squads, follower, leader)`: a follower copies its
  leader's verb, target, waypoint and score (`ekt_squads_apply` after the
  leaders have decided) and takes no row of thinking, on the CPU or the GPU,
  so the visible crowd can be larger than the think list. A follower copies
  only an action in its own legal list (`verb_id` re-indexed into that list);
  otherwise it keeps its last decision. No chains: a leader is never a
  follower. Sized at create, never grows, allocates nothing per call. Give the
  think list (or the crowd cursor's population) the leaders and independents;
  a leader other than `EKT_NO_ID` from `ekt_squads_leader_of` marks a row to skip.

- **Arena math (step 6).** The GPU ring is sized at create and never grows.
  For the brain graph of `B` rows the largest live tensor is the widest
  activation, `B * max(hidden, action_count) * 4` bytes (the first layer's
  input is `B * feature_count * 4`); every value of the graph lives in the
  slot's arena at once, so the arena must hold the features, the mask, every
  layer's output and the softmax scratch for `B` rows, plus the weights.
  `ekt_brain_max_batch(brain, &ring)` does this arithmetic for a ring and is
  the `max_batch` the GPU path accepts; `ekt_engine_measure_cutoff` reports it
  as `gpu_max_batch`. Everyone beyond it keeps their last action that frame.
- **Playstyles (step 7).** `styles = steady, aggressive` names the styles
  (the first is the default and is what the action blocks say) and
  `interrupt_style = aggressive` picks the one used while a row's interrupt
  flag is up. A `style <name>` block lists only what that style changes:
  `advance feature threat_level 0.5`, `advance bias 1.0`, `flank target threat
  -0.2`. All styles are slices of one weight set; each NPC row carries a
  `style_id` (`ekt_brain_style_id` by name) and the CPU thinker scores the
  batch in one pass, rows grouped by style, so a batch of one style costs what
  it did before. Under interrupt the brain's `interrupt_style` scores the row
  and the row's own style returns when the flag clears; the trace says which
  style scored the row. A style the brain lacks fails that row (it keeps its
  decision). A hot-swap keeps the style names. On the GPU profile
  `ekt_brain_bind_inputs_styled(brain, style, ...)` binds a style's slice to
  the same graph: group rows by style and run one pass per group
  (`crates/ekit-core/tests/styles.rs`, `tests/gpu.rs`). The C structs
  `EktNpcCandidates` and `EktTraceEntry` gained `style_id`, so this is
  **C ABI 8**: recompile against the new header; every function and status
  code of ABI 7 is unchanged.

- **Replay log (step 8).** The bug-report path. `ekt_replay_create(brain,
  adapter, capacity_bytes, max_rows, &log)` makes a fixed ring; after each
  `ekt_thinker_think_cpu` call, `ekt_replay_record(log, state_version, raw,
  stride, candidates, rows, before, after, &report)` copies the call's inputs
  and outputs into it (no allocation; the oldest calls go when it is full).
  Off the pulse, `ekt_replay_write(log, path)` saves one self-contained file:
  the brain, the adapter and the calls. `ekt_replay_check_file(path,
  &report)` re-decides every call anywhere on the deterministic CPU thinker
  and compares bit for bit; a mismatch names the record and the row. A
  reporter sends the file, a developer replays it without the game; a changed
  weight shows up as the first differing row. The log is bound to one pair:
  after a hot-swap, write it and create a new one. There is no training here;
  a training log is a separate, out-of-band job, built only if asked
  (`crates/ekit-core/tests/replay.rs`).

- **Replays of life (format 8).** A call on the life path records too, so a
  companion, a schedule or a Nemesis-style NPC re-decides from a bug report
  like any other. Right before `ekt_thinker_think_life`, copy the call's
  residents with `ekt_life_save_rows(life, residents, rows, words, len)`
  (`EKT_LIFE_ROW_WORDS` opaque words each: goal, plan, plan step, progress,
  pulses on goal, deadline, the goal an interrupt saved, the event ring);
  after it, `ekt_replay_record_life(log, ..., modes_or_NULL, pulse,
  residents, words, life)` stores the call, its pulse, each row's resident
  and every resident's state before and after the call. Between calls, push
  events with `ekt_life_push_event_recorded(life, log, resident, event)` and
  forget residents with `ekt_life_clear_recorded(life, log, resident)`.
  `ekt_replay_check_file` re-decides each life call from the state it
  carries and checks the decisions, the modes and every resident's state
  after the call bit for bit. `EktReplayReport` now says what differed
  first (`first_mismatch_kind`: decision, report, mode, perception or
  resident) and how many life records the file holds. The replay also runs
  life forward from call to call through the recorded events and counts
  the calls whose residents started from a state that does not follow
  (`unrecorded_life_records`, `first_unrecorded_life_record`): an event the
  game pushed without recording it, or calls missing in between (a live
  buffer with gaps). That is a warning, not a mismatch: every call still
  re-decides from the state it carries.
  *Why each record carries its residents' state* (and not one snapshot of
  the whole table at the start): a crash dump keeps only the last seconds,
  a ring drops its oldest calls, and a live stream drops frames when the
  viewer is slow; with the state in each record, any window of records
  re-decides on its own, with no keyframe to find and no table-sized
  snapshot (a table can hold far more residents than a call touches). It is
  how format 7 already stores each perceived row's memory. A row costs
  `1 + 2 * 34` words more (276 bytes, next to its 1,156-byte candidates). Logs without life are still written as format 7 or
  6; formats 1 to 7 load and re-decide exactly as before.
  *Trimming.* `ekt_replay_write_last(log, keep_calls, path)` writes only the
  last `keep_calls` calls (a crash dump's last seconds: count the calls in
  the window), and `ekt_replay_trim_file(in, keep_calls, out)` trims a saved
  file of any format; the calls left out count as dropped before the file
  was written. Plugins no longer walk the record layout themselves.
  The golden life battle (`tests/golden/battle-life.ekreplay`: six
  companions, three goals with plans and deadlines, events, an ambush
  interrupt, masked plan steps and a resident slot reused) re-decides to
  one digest on every CI platform (`crates/ekit-core/tests/replay_life.rs`).

- **Training log (step 8, built on request).** Learning stays off the pulse.
  `ekt_train_create(brain, capacity_bytes, &log)` makes a fixed ring; after a
  decision call, once the game knows what each decision earned,
  `ekt_train_record(log, state_version, adapter, raw, stride, candidates,
  rows, decisions, rewards, &n)` records each row's features, legal verbs,
  chosen verb/target/waypoint, style and reward (no allocation; the oldest
  rows go when full; a NaN reward keeps the row but training skips it).
  `ekt_train_write(log, path)` saves one file. Outside the game,
  `ekt_train_file(log, in.brain, out.brain, learning_rate, passes,
  max_change, &report)` (or `cargo run -p ekit-core --example train_brain`)
  moves each verb's score toward the reward the rows paid for it, one row at
  a time (least squares), so a verb's score means "what this verb earned in
  situations like this"; no weight moves more than `max_change`, and when a
  style's slice would, its whole change is scaled down together. The output
  is a readable text brain: diff it against the input and every change is one
  weight on one line. It goes in only through `ekt_slots_stage_files`, which
  replays a held-out batch and keeps the old brain on failure. Deterministic:
  the same log and settings give the same file. In
  `crates/ekit-core/tests/train.rs` NPCs explore three verbs in a world with a
  hidden reward rule, and the trained brain recovers the rule
  (`charge = hp - threat`, `hide = threat - 0.5`) and earns more on held-out
  situations. This is how NPCs that play against each other can improve: log
  the fights, train offline, hot-swap the result.

- **Helper process.** `ekt_remote_brain_load_file` loads the same files into
  `ekt-host`; `ekt_remote_think_cpu` runs the same thinker there and returns
  the same ids bit for bit (`crates/ekit-remote/tests/remote.rs`). Brains are
  re-loaded on `ekt_remote_respawn`; a think is refused with `BUSY` while a
  GPU job is in flight. Life, the budget filler, hot-swap and worker threads
  go through the host too (protocol 5; see the helper-process section).

- **Long-term life (step 3).** `goal <name>` blocks in the brain file
  (`feature`/`bias` lines for how attractive the goal is, `advance <action>
  <amount>`, a `plan` of up to `plan_len` actions, `complete_at`, `deadline`),
  plus `goal_weight`, `plan_bonus`, `plan_len` and `interrupt_goal` settings.
  `ekt_life_create` makes the fixed resident table (goal, goal target, plan,
  progress, age, deadline, last 8 events from `ekt_life_push_event`). A goal's
  own `target <feature> <weight>` lines decide which nominated target it is
  aimed at when picked (`goal_target_id`: the best `game score + sum(target
  feature * weight)`; no lines = best game score, as before); each verb still
  picks its own target when it acts.
  `ekt_thinker_think_life` runs the due goal clock, adds `goal_weight *
  advance` to each verb, and advances the goal. An interrupt switches the
  resident to `interrupt_goal`; when it clears the old goal resumes with its
  progress, and the trace says `EKT_TRACE_REASON_RESUMED_GOAL` (unless the
  supervisor's interrupt or veto reason applies that pulse; a row with no legal
  verb leaves its resident alone) (`crates/ekit-core/tests/life.rs`). CPU only, deterministic, no allocation
  per call. Through `ekit-remote` as `ekt_remote_life_*` / `ekt_remote_think_cpu_life` (protocol 5).
- **Plan length is the brain's (C ABI 9).** `plan_len = n` in the brain file
  (`1..=8`, default 4) sets how many steps a goal's plan may have; a `plan`
  line longer than it is a plain, line-numbered error. `ekt_brain_plan_len`
  reads it. The plan storage grew from 4 to 8 (`EKT_PLAN_LEN`, the
  `EktResidentInfo.plan` array, padded with `EKT_NO_ID` past the brain's
  length), so this is **C ABI 9**: recompile against the new header; every
  function and status code of ABI 8 is unchanged, the brain binary format is 6
  and the helper protocol 6. A soldier plans 4 moves, a diplomat 8.
- **The strategy sample: `examples/diplomat.brain`.** A ruler's court in a
  grand-strategy game, run once per ruler on the daily pulse with a resident
  table: eight court moves (`wait`, `send_envoy`, `send_gift`,
  `propose_marriage`, `sign_treaty`, `raise_levies`, `declare_war`,
  `sue_for_peace`), scored from treasury, prestige, war score, border threat,
  heir and truce against up to 32 nominated courts (diplomatic `distance`,
  relative `strength`); goals `forge_alliance` (an eight-step plan the
  `plan_bonus` leads: envoy, gift, envoy, gift, marriage, gift, treaty, wait;
  the treaty completes it), `prepare_for_war`, `conquer_neighbour` and the
  interrupt goal `survive_the_war`. The game lists the legal moves each day
  and performs the chosen one with its own systems; this file only scores
  them. `crates/ekit-core/tests/diplomat.rs`: the plan runs past four steps,
  the war interrupt forces `sue_for_peace`, and the alliance plan resumes
  with its step and progress when the war ends. How to write one: start from
  this file, keep the verbs your game can perform, map your daily fields in
  the adapter, and let the plan carry the long chain.
- **Hot-swap (step 4).** `ekt_slots_create` copies the live brain + adapter
  into two slots, with a few held-out replay rows. `ekt_slots_stage_files` /
  `ekt_slots_stage_text` (off the tick and the pulse) parse the new pair,
  check it against the live one (same `schema_version`, feature count,
  action and goal names, target features, layer shapes and adapter fields)
  and replay the held-out rows; anything else is refused with a plain
  error and the live pair stays. `ekt_slots_flip` at the pulse boundary
  makes the staged pair live (no allocation); `ekt_slots_live` returns the
  handles to think with. Decisions, legal lists and `EktLife` goals, plans
  and memory survive a swap (`crates/ekit-core/tests/swap.rs`). CPU only; through `ekit-remote` as `RemoteSlots` / `ekt_remote_slots_*`.

Step 9 (measurement): see `MEASUREMENTS.md`. `cargo run --release -p ekit-core --example measure`
prints a Markdown report of this machine's CPU thinker (ns per decision, 1
thread and one per core), GPU warmup and measured CPU/GPU cutoff, with the
adapter named; CI posts the same report from its Linux (lavapipe) and macOS
(Apple GPU) runners as a notice annotation on every run. Only numbers from
that run are printed. Not done: the same measurement beside a real-time game
with a real crowd, which needs the game (the owner runs `measure` there and
pastes the report).

## Perception and memory

Optional helpers that compute the standard stealth and companion features
the same way on every machine, so a game does not hand-roll vision cones,
suspicion meters and "where did I last see them". They run **outside** the
think call: the game hands them raw world facts before it, they write
plain feature columns into the rows the thinker reads, and a brain (and its
modes: `transition unaware -> suspicious when suspicion >= 0.3`) uses them
like any other feature. A game that does not call them loses nothing.
`examples/stealth_guard_perception.brain` (+ `.adapter`) is the alert-level
guard of `stealth_guard_modes.brain` driven entirely by them;
`examples/companion_perception.brain` tells friends from threats.

**For designers: the features.** One value per NPC per pulse, by name (an
adapter field `perceive.<name>` feeds it to a brain feature):

| Output | Meaning |
|---|---|
| `suspicion` | 0..1 meter: rises by `suspicion_rise * stimulus` each pulse, where `stimulus = max(seen, heard_noise * hearing_weight, hurt)`; multiplied by `suspicion_decay` every pulse (`ekt_memory_half_life_decay(n)` gives the factor for a half-life of `n` pulses); exactly 0 once below 1/4096 |
| `seen` | how clearly the best-seen hostile target is seen this pulse, 0..1 |
| `seen_player` | 1 if `seen >= seen_threshold` (a real sighting), else 0 |
| `last_seen_age` | pulses since the last-known position was set (by a sighting, a heard noise or damage from a known attacker); `max_age` when there is none |
| `last_seen_dist` | distance from the NPC to the last-known position (`vision_range` when there is none) |
| `heard_noise` | loudest noise this pulse, 0..1 |
| `hurt` | damage taken this pulse, 0..1 |
| `searched_nearby` | how much of the area around the last-known position the NPC has already searched, 0..1 |
| `has_last_known` | 1 if there is a last-known position |
| `max_threat` | the highest threat among the characters the NPC knows |

Per target, `familiarity` (rises while a character is seen, decays very
slowly) and `threat` (rises while a hostile character is seen and when it
deals damage, decays) go into the brain's target features of those names
(`target_features = distance, familiarity, threat`), so `target threat
1.5` aims a shot at whoever hurt the NPC and `target familiarity 2.0` makes
a companion stand by an old friend.

**The maths** (exact IEEE operations only: `+ - * /`, `sqrt`,
comparisons, `floor`; no `exp`, `pow` or trigonometry):

- *Vision*: 0 if the game's raycast was blocked (`occluded`) or the target
  is beyond `vision_range`; otherwise `(1 - dist / vision_range) * angle *
  light * (1 - cover)`. `angle` compares the dot product of the facing and
  the direction to the target with the cosines of two half-angles the
  game passes (`vision_cos_fov`, `vision_cos_peripheral`): 1 inside the
  full cone or within `vision_near`, falling linearly from
  `peripheral_weight` to 0 across the peripheral band, 0 behind. `light`
  is `light_floor + (1 - light_floor) * target.light`.
- *Hearing*: `loudness * hearing * (1 - d^2 / radius^2)` inside the
  noise's radius (squared distance, no square root). The loudest noise
  counts; at or above `hearing_threshold` it is a stimulus and, without a
  sighting, moves the last-known position to the noise.
- *Damage*: `hurt = damage`; the attacker (if it is one of the NPC's
  targets) becomes the last-known position and gains `threat_damage *
  hurt`.
- *Searching*: a pulse with `EKT_PERCEIVE_SEARCHING` marks the grid cell
  (`floor(pos / search_cell)` per axis) the NPC stands in with weight 1,
  decaying by `search_decay` a pulse and forgotten below 1/64;
  `ekt_memory_mark_searched` marks any spot (a locker it opened).
  `searched_nearby` sums the weights within `search_radius` of the
  last-known position, divided by `search_full`.

**For integrators: one pulse.**

```c
EktMemoryConfig cfg;  ekt_memory_config_default(&cfg);   /* tune, then: */
EktMemory *mem;       ekt_memory_create(&cfg, npc_count, &mem);
EktPerceptionBinding bind;  ekt_memory_bind(brain, adapter, &bind);   /* once */

/* each pulse, per awake NPC: an EktPerceiveInput with its memory row, eye
   position, facing, hearing, damage, and up to EKT_PERCEIVE_MAX_TARGETS
   targets (position, light, cover, hostile, occluded = your raycast) */
ekt_memory_perceive(mem, inputs, n, noises, noise_count);
ekt_memory_write_features(mem, &bind, rows, n, raw, raw_len, row_stride);
ekt_memory_write_target_features(mem, &bind, rows, n, cands);
ekt_memory_fill_search(mem, row, spots, spot_count, &cands[i], NULL);  /* optional */
ekt_thinker_think_cpu(...);   /* as before */
```

The engine never raycasts: occlusion, light and cover are the game's
numbers. Positions and facings are in any units and any axes (nothing here
knows which way is up); cosines are passed, never angles. The table is
allocated once (`rows` NPCs; per row a ring of `EKT_MEMORY_MAX_STIMULI` = 8
recent stimuli, `EKT_MEMORY_MAX_SEARCHED` = 16 searched spots and
`EKT_MEMORY_MAX_KNOWN` = 8 known characters; when full the oldest stimulus
or the weakest spot or character is replaced), and no per-pulse call
allocates. Rows not named in a perceive call keep their state (they
neither decay nor age); `ekt_memory_reset_row` forgets an NPC. A bad input
(a row out of range or named twice, a non-finite value, a reserved word
set) fails the whole call and changes nothing.

*The binding.* `ekt_memory_bind(brain, adapter, &bind)` maps each output to
the raw column of the adapter field `perceive.<output>`:

```text
map perceive.suspicion -> suspicion scale=1 bias=0 default=0
map perceive.last_seen_age -> last_seen_age scale=1 bias=0 default=600
map health -> hp_ratio scale=0.01 bias=0 default=1
```

so the adapter stays the one place that says where a feature comes from,
and a brain cannot tell a helper's feature from the game's own. A
misspelt `perceive.` field is a plain adapter error. With `adapter` NULL
(think calls on feature rows), each output goes to the brain feature of
the same name. Target features named `familiarity` and `threat` get those.
`EktPerceptionBinding` is plain data: a game may also fill it by hand.

*Search waypoints.* `ekt_memory_propose_search` (or `_fill_search`,
straight into the candidates' waypoint slots, with the distance as cost)
takes the game's candidate spots (navmesh points, cover) and returns those
within `search_radius` of the last-known position whose cell is not yet
searched (`search_skip`), nearest first, ties to the lower id: the same
order on every machine.

*Reading it.* `ekt_memory_view` (outputs, last-known position, ring sizes),
`ekt_memory_stimulus` (newest first), `ekt_memory_known_target`;
`ekt_perceive_vision` and `ekt_perceive_hearing` are the per-target
formulas on their own, no table needed.

*Replays.* `ekt_memory_perceive_recorded(mem, replay, &bind, first_row,
...)` is `ekt_memory_perceive` that first stores the call in the replay
log: its world facts and the memory of each named row before the call
(replay format 7; a log without perception records is still written as
format 6). `ekt_replay_check_file` re-runs each recorded perceive call,
writes its features the way the game did (decision row `first_row + i`
from input `i`; `EKT_NO_ID` = none), requires those columns and target
features to equal the recorded rows bit for bit, and re-decides. CI
re-perceives and re-decides a recorded squad of guards
(`tests/golden/battle-perception.ekreplay`) on every platform, and
evolves a busy memory table for 10,000 pulses to fixed bits. C ABI stays
1: only functions and structs were added.

## Build and test

```sh
cargo check --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo fmt --check
```

GPU tests skip (print `SKIP`) when no adapter exists. Set `EKT_REQUIRE_GPU=1` to make a
missing adapter fail instead. On headless Linux, Mesa's lavapipe works:
`apt install mesa-vulkan-drivers`.

### Build without a GPU

The CPU thinker, brains, adapters, curves, hot-swap, crowd, goals, replay
and the trainer need no GPU and no `wgpu`. The features:

- `ekit-core`: feature `gpu` (off by default). `cargo build -p ekit-core` is
  the CPU-only engine: a handful of small crates, no shader compiler, nothing that
  needs a device. `--features gpu` adds the headless context, the fixed ring,
  the graph executor and the GPU thinker. The option and report types
  (`RingConfig`, `EngineOptions`, `TickCostModel`, ...) stay in both builds.
- `ekit-ffi`: features `gpu` and `remote`, both on by default so the workspace
  build and the C examples are unchanged. `cargo build -p ekit-ffi
  --no-default-features` is the CPU-only library: the **same header and the
  same 145 symbols**; a GPU entry point then returns `EKT_STATUS_NO_ADAPTER`
  with `ekt_last_error_message` saying "built without GPU support", and a
  `ekt_remote_*` entry point returns `EKT_STATUS_HOST_SPAWN_FAILED`. A C
  program links against either library without changing a line. The release
  `.so` is about 1 MB; the debug static library 38 MB instead of 280 MB.
- `ekit-remote`: feature `gpu` (on by default); the helper is still built with
  the GPU engine for now.

CI builds and tests the CPU-only configuration on every push (`cpu_only`
job) and checks that `ekit-core` alone pulls no GPU crate.

### Releases

Pushing a tag `vX.Y.Z` runs `.github/workflows/release.yml`, which builds on
Linux, macOS and Windows and attaches to the GitHub release, per platform,
`ekit-<tag>-<os>.zip` (full `ekt` library, the `ekt-host` helper,
`include/ekt.h`, the C examples and the sample brains) and
`ekit-<tag>-<os>-cpu.zip` (the CPU-only library and the same header).

Regenerate the C header after changing the FFI:

```sh
cargo install cbindgen --version 0.29.4 --locked
(cd crates/ekit-ffi && cbindgen --config cbindgen.toml --crate ekit-ffi --output include/ekt.h)
```

C smoke tests: `crates/ekit-ffi/examples/c/smoke.c` (sync, plus the ABI 6 row ops),
`crates/ekit-ffi/examples/c/async_smoke.c` (async tickets),
`crates/ekit-ffi/examples/c/tick_loop.c` (budgeted job driven by `ekt_engine_tick`),
`crates/ekit-ffi/examples/c/remote_loop.c` (out-of-process helper with kill + respawn) and
`crates/ekit-ffi/examples/c/think_cpu.c` (text brain + adapter on the CPU thinker, no GPU).

## Licence

Copyright (c) 2026 Suah Peters.

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. Both allow use in closed-source and console games; keep the
copyright notice and the licence text with the library.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in this project by you, as defined in the
Apache-2.0 license, shall be dual licensed as above, without any additional
terms or conditions.

The Brain Workbench (the designer tools in the separate `Ekit-workbench`
repository) is not covered by this licence.
