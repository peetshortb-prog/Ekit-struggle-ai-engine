# Measurements

Every number here comes from a program in this repository, run on the
machine and on the date named with it. Numbers differ a lot between
machines: read them as "this program, on that hardware, that day", and run
the programs on your own.

| Program | What it prints | Command |
|---|---|---|
| `think_bench` | CPU thinker: ns per NPC row at several batch sizes and thread counts. Needs no GPU build. | `cargo run --release -p ekit-core --example think_bench` |
| `measure` | A Markdown report: CPU thinker (ns per decision, 1 thread and one per core), GPU warmup, measured CPU/GPU cutoff. | `cargo run --release -p ekit-core --features gpu --example measure` |
| `crowd_vs_script` | One batch against one script per NPC (section 1.4). | `cargo run --release -p ekit-core --features gpu --example crowd_vs_script` |
| `replay_record_bench` | What recording one 10,000-row tick costs, per record call (plain, life, format 12); with `EKT_RECORD_OUT=<dir>` it also writes the logs, to compare two builds byte for byte. | `cargo run --release -p ekit-core --example replay_record_bench` |
| `replay_size` | Where a recording's bytes go (`groups`), each file in format 12 and 13 (`compare`), and recording a synthetic 10,000-unit RTS battle: bytes per row and per-tick write cost (`record`; `spec/replay-v13.md` appendix A). | `cargo run --release -p ekit-core --example replay_size -- record` |
| `frame_cost` | Per shape of call, ns per row of the median and of the slowest 256-row `think_range` slice: what sizes a frame's slice (section 1.5). Needs no GPU build. | `cargo run --release -p ekit-core --example frame_cost` |

`measure` and `crowd_vs_script` drive the GPU engine, so they need the
`gpu` feature (without it cargo answers `target 'measure' in package
'ekit-core' requires the features: 'gpu'`). CI posts both reports from its
Linux (lavapipe, software GPU) and macOS (Apple GPU) runners on every run.
Measurements beside a real game are in
[docs/case-study-bannerlord.md](docs/case-study-bannerlord.md).

The published figures are for an otherwise idle machine, except where a
section says the machine was busy: there is no number here yet for an idle
x86_64 desktop, Windows or Linux, and section 1.3 is the only x86_64
measurement, taken on a busy laptop. Expect a loaded or shared machine to
be much slower: the round-3 runtime review, re-running section 1.5's
per-slice measurement on a shared machine under load, saw the figures move
by about 2.5 times. Budget
a frame from your own measurements on the target machine, idle and loaded.

## 1. CPU thinker

### 1.1 GitHub macOS runner, 2026-10-31 (commit 822d990)

Program: `measure`. macOS aarch64, 5 cores (GitHub-hosted runner; CPU model
not recorded), release build.

ns per NPC decision (median call):

| role | rows | 1 thread | 5 threads |
|---|---:|---:|---:|
| sample role 5f x 4a | 64 | 111 | 107 (1 thread: under 512 rows a batch stays on the caller's thread) |
| role 32f x 16a | 64 | 463 | 441 (1 thread) |
| sample role 5f x 4a | 512 | 111 | 128 (5 threads, 0.87x) |
| role 32f x 16a | 512 | 462 | 302 (5 threads, 1.53x) |
| sample role 5f x 4a | 4096 | 113 | 54 (5 threads, 2.07x) |
| role 32f x 16a | 4096 | 508 | 109 (5 threads, 4.64x) |

### 1.2 Sandbox, 2 cores, 2026-10-31

Program: `measure`. A 2-core sandbox (CPU model not recorded), release
build. Sample role, 8192 rows: 1.4 ms per call on 1 thread. 2 threads:
1.7-1.9x on the 32x16 role at 8192 rows.

### 1.3 Windows x86_64 laptop, 2026-11-11 (commit 6f7d53c): reviewer measurement

Measured by the runtime reviewer of review round 1, not by CI. Program:
`think_bench`, unchanged, two runs, 1 thread. Windows 11, Intel Core
i7-9750H (6 cores / 12 threads, 2.6 GHz, a 2019 laptop CPU), 32 GB, power
plan "Balanced", rustc 1.99, release build. **The machine was not idle:**
other processes held about 35 % of the CPU during the runs, so these are a
range, not a best case.

| role | ns per NPC row, 1 thread |
|---|---:|
| sample role 5f x 4a | 403 to 795 |
| role 32f x 16a, 4 target features | 1,381 to 3,286 |

That is 3.6x to 7x (sample role) and 2.7x to 7x (32x16 role) slower than
the macOS runner's figures in 1.1. Older hardware and the background load
explain some of it; how much is not known. The commit measured is before
the batch tiling and the smaller thinker workspace (see `CHANGELOG.md`).

### 1.4 One batch vs one script per NPC (stand-in scene), sandbox, 2026-10-31

Program: `crowd_vs_script`. Every NPC decides once per frame. The "script"
is one object and one function call per NPC doing exactly the engine's
arithmetic (adapt, score every legal verb against every target, supervisor,
pick), no batching: the floor of what a per-NPC script costs. The engine's
batch must decide the same verbs and targets; the program checks it.

The 2-core sandbox of 1.2 (release), sample role:

| NPCs | script per NPC | engine batch, 1 thread | engine batch, 2 threads |
|---:|---:|---:|---:|
| 1024 | 0.10 ms | 0.16 ms | 0.11 ms |
| 4096 | 0.43 ms | 0.78 ms | 0.48 ms |
| 16384 | 1.83 ms | 3.44 ms | 2.10 ms |

On one thread the engine's batch is about 1.5-2x slower per decision than
this minimal script: it also selects waypoints, keeps rows legal, records
traces and counts non-finite rows. Two threads bring it level on 2 cores.
Use Fatelock for the frame budget, determinism, replays and hot-swap, not for
single-core speed; a real game script also costs more than this floor.

### 1.5 Worst cost of a row, for bounding a frame: Windows x86_64 laptop, 2026-11-12 (library at commit 6e1b263)

Program: `frame_cost`, two runs, 60 passes each (960 slices per shape).
It decides 4,096 rows in slices of 256 through `think_range` on one
thread, as a frame that decides 256 NPCs would ([docs/integration.md](docs/integration.md),
"Bounding a frame"), and reports per row the median slice and the slowest
slice it saw. The machine of 1.3 (Intel Core i7-9750H, Windows 11, rustc
1.99, release build), **not idle**: other programs were running, which is
what the slowest slice catches.

| shape | median ns per row | slowest slice, ns per row |
|---|---:|---:|
| sample role 5f x 4a, 2 targets | 334 to 347 | 1,573 to 2,025 |
| sample role, 32 targets, every row traced | 657 to 722 | 2,913 to 3,762 |
| sample role, 2 targets, why snapshot | 855 to 1,021 | 3,005 to 3,386 |
| sample role, 64 candidates per row | 4,464 to 4,497 | 23,541 to 51,923 |
| role 32f x 16a, 8 targets | 1,489 to 1,568 | 5,665 to 7,570 |
| role 32f x 16a, 32 targets, every row traced | 3,503 to 3,544 | 9,550 to 12,135 |
| role 32f x 16a, 32 targets, why snapshot | 6,323 to 6,694 | 15,804 to 33,971 |

The slowest slice is 3x to 12x the median here, and it moved between two
runs minutes apart: it is an observation on a busy machine, not a bound.
Size `rows_per_frame` from a run on the hardware you ship on, with your
brain, and leave room.

## 2. GPU profile (experimental)

### 2.1 GitHub macOS runner, 2026-10-31 (commit 822d990)

Program: `measure`. The runner of 1.1; Apple Paravirtual device (Metal,
IntegratedGpu).

GPU warmup: 18 dispatches in 28.5 ms at load; the first `add` dispatch
19.5 ms, every other kernel under 1.3 ms first run, all under 0.8 ms second
run.

Measured CPU/GPU cutoff (CPU `think_batch` vs one GPU pass of the brain
graph plus the action pick, median of 5). `measure` now times the full
`GpuThinker::think_batch` instead, so these GPU figures are out of date
until its next CI report replaces them:

| role | rows | CPU | GPU | cutoff |
|---|---:|---:|---:|---|
| sample 5f x 4a | 8192 | 0.63 ms | 1.05 ms | never (up to 8192) |
| 32f x 16a | 2048 | 0.61 ms | 0.75 ms | |
| 32f x 16a | 4096 | 1.21 ms | 1.07 ms | **GPU from 4096 rows** |
| 32f x 16a | 8192 | 2.58 ms | 1.55 ms | |

The engine measures the cutoff on the player's machine at load
(`ekt_engine_measure_cutoff`); a fresh thinker's cutoff is "never".

### 2.2 Sandbox, llvmpipe (software GPU), 2026-10-31

Program: `measure`. The 2-core sandbox of 1.2. Sample role, 8192 rows:
software GPU 33 ms against 1.4 ms on the CPU; cutoff never.
