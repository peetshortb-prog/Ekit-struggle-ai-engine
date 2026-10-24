# Ultimate AI Engine

High-performance Rust, WGPU compute tensor graphs, SOA layouts, C-ABI wrappers.

## Layout

```
crates/
  uae-core/   tensors (SOA), CPU reference kernels, compute graph, wgpu context,
              fixed GPU ring buffer, WGSL kernels, GPU executor
  uae-ffi/    C ABI over uae-core (cdylib + staticlib), header in include/uae.h
```

Pinned: `wgpu = 30.0.1`. MSRV: Rust 1.88.

## Architecture

**Tensors (`uae_core::tensor`).** `TensorStore` keeps every tensor's elements in one
contiguous `f32` arena; offsets, lengths, shapes and strides live in separate parallel
arrays (structure of arrays). Capacity is fixed at construction: inserting past it returns
`CapacityExceeded`, it never reallocates.

**Graph (`uae_core::graph`).** A static dataflow graph (add, mul, matmul) built once and
shape-checked at build time. Values and nodes are SOA arrays in topological order.
`CpuExecutor` runs it with the reference kernels in `uae_core::cpu`; these are the ground
truth for GPU tests.

**GPU context (`uae_core::gpu::GpuContext`).** Headless instance/adapter/device. Returns
`CoreError::NoAdapter` instead of panicking when there is no adapter. wgpu's uncaptured
device errors are captured and surfaced as `CoreError::Device`.

**Ring buffer (`uae_core::gpu`, `ring.rs`).** All GPU memory is allocated once in
`GpuEngine::new`:

| buffer          | usage                       | size                         |
|-----------------|-----------------------------|------------------------------|
| arena           | STORAGE, COPY_SRC, COPY_DST | frames x arena segment       |
| uniforms        | UNIFORM, COPY_DST           | frames x dispatches x stride |
| upload[frame]   | MAP_WRITE, COPY_SRC         | uniform records + input data |
| readback[frame] | MAP_READ, COPY_DST          | output data                  |

Each frame acquires the next ring slot, waits for that slot's previous submission (its
fence), re-maps its upload buffer and resets bump cursors. Inputs and per-dispatch
parameters are written into the mapped upload buffer and copied to the GPU with
`copy_buffer_to_buffer`. `Queue::write_buffer` is deliberately not used because wgpu
creates a staging buffer on every call. One bind group, created at init, binds a single
arena segment and a single parameter record using **dynamic offsets**, so selecting a
slot or a dispatch never creates a bind group.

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

**Kernels (`gpu/kernels.wgsl`).** `add_main`, `mul_main` (64-wide workgroups) and
`matmul_main` (8x8, naive). All tensors are addressed as element offsets into the bound
arena segment.

**FFI (`uae-ffi`).** `extern "C"` functions with opaque handles (`UaeEngine`, `UaeGraph`,
`UaePlan`), create/destroy pairs, `UaeStatus` error codes, and a per-thread last-error
message. Every entry point runs inside `catch_unwind`, so a panic comes back as
`UAE_STATUS_PANIC` and never unwinds into C. Op codes and status values coming from C are
taken as integers, so out-of-range values are rejected rather than causing UB.
`uae_plan_run` rejects output views that overlap inputs or each other, and it doesn't
heap-allocate.

## Build and test

```sh
cargo check --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo fmt --check
```

GPU tests skip (print `SKIP`) when no adapter exists. Set `UAE_REQUIRE_GPU=1` to make a
missing adapter fail instead. On headless Linux, Mesa's lavapipe works:
`apt install mesa-vulkan-drivers`.

Regenerate the C header after changing the FFI:

```sh
cargo install cbindgen --version 0.29.4 --locked
(cd crates/uae-ffi && cbindgen --config cbindgen.toml --crate uae-ffi --output include/uae.h)
```

C smoke test: see `crates/uae-ffi/examples/c/smoke.c`.
