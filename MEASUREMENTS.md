# Measurements (build-order step 9)

Only numbers from a run are written here, with the machine that ran them.
`cargo run --release -p ekit-core --example measure` prints the first two
sections for any machine; `crowd_vs_script` prints the third. CI posts both
from its Linux (lavapipe, software) and macOS (Apple GPU) runners on every run.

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

Measured CPU/GPU cutoff (CPU `think_batch` vs one GPU pass of the brain graph plus the action pick, median of 5; since the three-ids GPU profile the cutoff measures `GpuThinker::think_batch`, the layers on the GPU and the full CPU decision, so the next run of `measure` supersedes these GPU figures):

| role | rows | CPU | GPU | cutoff |
|---|---:|---:|---:|---|
| sample 5f x 4a | 8192 | 0.63 ms | 1.05 ms | never (up to 8192) |
| 32f x 16a | 2048 | 0.61 ms | 0.75 ms | |
| 32f x 16a | 4096 | 1.21 ms | 1.07 ms | **GPU from 4096 rows** |
| 32f x 16a | 8192 | 2.58 ms | 1.55 ms | |

The first real cutoff: on this GPU a 32x16 brain pays off from about 4096 NPCs a frame; a 5x4 brain never does within 8192. The engine sets this at load (`ekt_engine_measure_cutoff`); a fresh thinker's cutoff is "never".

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

Read honestly: against a minimal script that does only the engine's own
arithmetic, the engine's single-threaded batch is about 1.5-2x slower per
decision (it also selects waypoints, keeps kept rows legal, records traces and
counts non-finite rows), and its threads bring it level on 2 cores and ahead on
more. The engine's case is not raw per-decision speed on one core: it is the
frame budget (never over the time you give it), followers that cost nothing,
hot-swap, the trace, the replay, and the GPU above the measured cutoff. A real
game script costs more than this floor; that number comes from the run beside
a game.

Profile (callgrind, sample role, 1024 rows): `think_impl` own work 37%,
softmax 14% (exp 5%), matmul 12%, waypoint pick 6% (now set-bit iteration),
bias 2%, copies 3%.

## 4. Beside a real-time game

**Preliminary.** Mount & Blade II: Bannerlord v1.4.8 with the Ekit mod
(separate folder, step 10), measured 2026-11-02 on the owner's Windows PC.
The CPU model was not recorded for this run yet; it will be added with the
next one. The mod is still being tuned, so these numbers will move.
The mod prints engine ms/frame, decisions/frame and game fps every 5 s;
the battle was run with the engine off and on.

Battle: about 300-500 soldiers in 7-8 formations, 128-512 decision rows per
frame.

| | engine off | engine on (latest build) |
|---|---:|---:|
| engine decision time | - | 0.3-0.6 ms/frame |
| game fps, median | 66 | 48 |
| game fps, minimum | 42 | 27 |
| time at 40 fps or more | | 70% |
| at 250-350 soldiers | ~66 fps | ~41 fps |

Read honestly: the engine's own decision time (0.3-0.6 ms per frame for
128-512 rows) does not explain the fps gap. The remaining cost was in the
mod's game-side work: gathering agent positions (about 3 ms per frame) and
soldiers on scripted movement. Earlier builds ran at 11-19 fps until the
mod capped how many movement orders it issues. Next: record the CPU model and
re-run as the mod is tuned.
