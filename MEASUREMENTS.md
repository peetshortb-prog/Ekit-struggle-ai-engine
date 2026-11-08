# Measurements

Every number here comes from a program in this repository, run on the
machine named with it. `cargo run --release -p ekit-core --example measure`
prints sections 1 and 2 for any machine; `--example crowd_vs_script` prints
section 3. CI posts the `measure` report from its Linux (lavapipe, software
GPU) and macOS (Apple GPU) runners on every run. Measurements beside a real
game are in [docs/case-study-bannerlord.md](docs/case-study-bannerlord.md).

## 1. GitHub macOS runner, 2026-10-31 (commit 822d990)

macOS aarch64, 5 cores, Apple Paravirtual device (Metal, IntegratedGpu), release build.

CPU thinker, ns per NPC decision (median call):

| role | rows | 1 thread | 5 threads |
|---|---:|---:|---:|
| sample role 5f x 4a | 64 | 111 | 107 (1 thread: under 512 rows a batch stays on the caller's thread) |
| role 32f x 16a | 64 | 463 | 441 (1 thread) |
| sample role 5f x 4a | 512 | 111 | 128 (5 threads, 0.87x) |
| role 32f x 16a | 512 | 462 | 302 (5 threads, 1.53x) |
| sample role 5f x 4a | 4096 | 113 | 54 (5 threads, 2.07x) |
| role 32f x 16a | 4096 | 508 | 109 (5 threads, 4.64x) |

GPU warmup: 18 dispatches in 28.5 ms at load; the first `add` dispatch 19.5 ms, every other kernel under 1.3 ms first run, all under 0.8 ms second run.

Measured CPU/GPU cutoff (CPU `think_batch` vs one GPU pass of the brain graph plus the action pick, median of 5). `measure` now times the full `GpuThinker::think_batch` instead, so these GPU figures are out of date until its next CI report replaces them:

| role | rows | CPU | GPU | cutoff |
|---|---:|---:|---:|---|
| sample 5f x 4a | 8192 | 0.63 ms | 1.05 ms | never (up to 8192) |
| 32f x 16a | 2048 | 0.61 ms | 0.75 ms | |
| 32f x 16a | 4096 | 1.21 ms | 1.07 ms | **GPU from 4096 rows** |
| 32f x 16a | 8192 | 2.58 ms | 1.55 ms | |

The engine measures the cutoff on the player's machine at load (`ekt_engine_measure_cutoff`); a fresh thinker's cutoff is "never".

## 2. Sandbox, 2 cores, llvmpipe (software GPU), 2026-10-31

Sample role 8192 rows: CPU 1.4 ms, software GPU 33 ms; cutoff never. 2 threads: 1.7-1.9x on the 32x16 role at 8192 rows.

## 3. One batch vs one script per NPC (stand-in scene)

`crowd_vs_script`: every NPC decides once per frame. The "script" is one
object and one function call per NPC doing exactly the engine's arithmetic
(adapt, score every legal verb against every target, supervisor, pick), no
batching: the floor of what a per-NPC script costs. The engine's batch must
decide the same verbs and targets; the program checks it.

Sandbox (2 cores, release), sample role:

| NPCs | script per NPC | engine batch, 1 thread | engine batch, 2 threads |
|---:|---:|---:|---:|
| 1024 | 0.10 ms | 0.16 ms | 0.11 ms |
| 4096 | 0.43 ms | 0.78 ms | 0.48 ms |
| 16384 | 1.83 ms | 3.44 ms | 2.10 ms |

On one thread the engine's batch is about 1.5-2x slower per decision than
this minimal script: it also selects waypoints, keeps rows legal, records
traces and counts non-finite rows. Two threads bring it level on 2 cores.
Use Ekit for the frame budget, determinism, replays and hot-swap, not for
single-core speed; a real game script also costs more than this floor.
