# The determinism contract

Fatelock's central promise: **the same inputs give the same decisions, bit for
bit, on every machine.** This page says exactly what that covers, what it
does not, how it is tested, and what the game (the host) must not do to
keep it.

## What is bit-identical

On the CPU decision path, the same inputs give the same verb, target and
waypoint ids, the same scores and the same traces, bit for bit. This holds
on Windows, macOS and Linux, on x86_64 and ARM, and on WebAssembly. The
tested targets are under [Platform tiers](#platform-tiers).

"The CPU decision path" means every CPU think call:

- `ekt_think`, the 1.0 call, with or without a life table and with any
  of its options;
- the deprecated `ekt_thinker_think_cpu`, `ekt_thinker_think_compact`,
  `ekt_thinker_think_life`, and `ekt_thinker_think_budget` in fixed-rows
  mode;
- the same calls through the helper process (`ekt_remote_think_cpu`,
  `ekt_remote_think_cpu_life`, `ekt_remote_think_budget` in fixed-rows
  mode);
- `ekt_explain_row`, and replay checks.

Why it holds:

- **Only exactly specified math.** IEEE 754 fixes `+ - * /`, `sqrt` and
  conversions exactly, but not `exp`. So the decision path never calls the
  platform's `exp`. Softmax and the logistic curve use the engine's own
  (`ekit_core::dmath::exp`, within 2 ulp, built from exact operations only).
- **The host's CPU float modes don't change it.** Game engines often switch
  a thread to flush-to-zero / denormals-are-zero (x86 MXCSR FTZ/DAZ, Arm
  FPCR FZ) or another rounding mode for speed. That changes results wherever
  a value is subnormal. So every decision call, and every worker thread,
  puts the IEEE defaults in place for the call and restores the host's
  modes on return (`ekit_core::fpenv`). Reading the register costs a few
  cycles; it is written only when the host's modes differ.
  `crates/ekit-core/tests/float_modes.rs` decides a battle built on a
  subnormal with the host modes on.
- **A host that traps on float exceptions is safe.** See
  [Float exceptions](#float-exceptions) below.
- **Threads never split a row.** `ekt_thinker_create(brain, max_batch,
  max_trace, threads, &thinker)` splits a batch over worker threads by whole
  rows, so each row is computed by the same code in the same order whatever
  the thread count. Decisions, report and traces are bit for bit what one
  thread gives (`crates/ekit-core/tests/thinker_threads.rs`). The same holds
  for the helper's threads.
- **Same rows, same bits, any layout.** Compact rows
  (`ekt_thinker_think_compact`) decide bit for bit as the same rows in full.
  A brain without curves, considers or the newer lines scores bit for bit as
  it did before those lines existed; a `consider` gate of exactly 1 changes
  nothing.
- **Variety is exact.** `variety = N` draws from a hash of the row's
  `variety_seed` and the NPC id, not from a random generator, so the same
  seed picks the same verb everywhere.
- **Priority crowds are repeatable.** In fixed-rows mode the same
  priorities and ages pick the same rows (ties break by lower index).
- **Training is deterministic.** The same training log and settings give the
  same brain file.

### Float exceptions

The maths computes through overflow and NaN on purpose. A thread with the
invalid, divide-by-zero or overflow exception unmasked (`_controlfp_s`,
`feenableexcept`; some engines' debug builds) would otherwise take a
hardware trap inside the call.

- For the length of each call, every float exception is masked.
- On return, the host's control word and its sticky exception flags are
  put back exactly. The host sees neither the engine's modes nor the flags
  the engine's maths raised.
- Registers covered: x86_64 MXCSR; 32-bit x86 MXCSR and the x87
  environment; AArch64 FPCR and FPSR.
- `crates/ekit-core/tests/float_modes.rs` runs an overflowing row with the
  exceptions unmasked.
- Calls that are not decision calls (explain, perception, loading) mask
  the exceptions too and leave the host's float modes as they are.

## What is not

- **The wall-clock crowd budget (opt-in).** A crowd is fixed-rows by
  default (256 NPCs per frame, or `ekt_crowd_set_fixed_rows(crowd, n)`).
  Opting in to the wall-clock budget (`ekt_crowd_set_fixed_rows(crowd, 0)`;
  Rust `CrowdCursor::with_wall_clock_budget`) makes which NPCs a frame
  reaches depend on the machine's speed. Each decision it makes is
  deterministic, but the set of rows decided in a frame is not; such frames
  report `wall_clock = 1`. Keep the fixed default for lockstep or replays.
- **The GPU paths** (experimental): the GPU tensor engine, the GPU thinker
  and GPU jobs through the helper. GPU float sums may differ by driver and
  are tree-ordered in f32, so they are not bit-identical to the CPU nor
  between differently sliced plans. The GPU thinker feeds GPU logits to the
  CPU's own decision code, so verb, target and waypoint match the CPU
  thinker for every row whose two best verbs are not within the GPU's
  floating-point noise (its test runs 5120 rows with 0 differences, but that
  is a measurement, not a promise). A K-split matmul is equal to rounding,
  not bit-identical. `ekt_brain_build_graph` (GPU) also ignores `consider`,
  per-verb switch, timing, target and `remember` lines.
- **Measured times.** `measured_cpu_ns`, `spent_ns` and every other timing
  field are measurements of this run on this machine. A replay recording
  stores `measured_cpu_ns` as 0, so the same calls give the same file bytes.

## How it is tested

The promise is tested, not assumed.

- **Golden replays.** `crates/ekit-core/tests/golden.rs` holds a battle
  recorded once on Linux x86_64 (`tests/golden/battle.uaereplay`: every verb,
  every curve kind, two styles, interrupts, rows with nothing legal). CI
  re-decides it on Linux x86_64 and ARM64, macOS ARM, Windows x86_64 and
  WebAssembly (wasmtime) against one digest, an FNV-1a hash over every
  decision's bits (the tiers are below). If any of them decides
  a single bit differently, the test fails and says where. CI also
  re-decides the older golden battles (`battle-format2.uaereplay`,
  `battle-format3.uaereplay`), so older replay formats keep working.
- **Decision-math version.** Every replay file carries the decision-math
  version it was decided with (`DECISION_MATH_VERSION`, replay format 2 and
  later); a file from other math says so instead of silently failing to
  match. Replay format 3 also records the verb clock; replay format 4
  stores the wider rows (32 targets, 64 verbs). Older files still load
  (format 1 as math version 1) and are widened on read; CI re-decides an
  older golden battle widened this way.
- **Threads, compact rows, the helper.** `thinker_threads.rs` (threads vs
  one thread), the compact-row tests, and
  `crates/ekit-remote/tests/remote.rs::pulse_through_the_host_matches_in_process`
  (six life pulses, a threaded brain, five fixed-rows budget frames with
  squads and replay, a hot-swap and a host loss against the in-process
  functions: every id, score bit, trace and replay file is identical).
- **C examples in CI.** `crates/ekit-ffi/examples/c/think_cpu.c` records a
  replay, writes it, and re-decides it bit for bit, on Linux, macOS and
  Windows (MSVC). `replay_check.c` re-decides the golden battles through
  the C ABI on Linux ARM64 and WebAssembly (wasi-sdk), and is linked for
  Android and iOS.

- **Check it on your own hardware.** The desync-check kit
  (`crates/ekit-ffi/examples/c/desync_check.c`, or `cargo run --release -p
  ekit-core --example desync_check`) re-decides the golden battles on any
  target through the C API, with and without flush-to-zero, and prints a
  PASS/FAIL report; see [desync-check.md](desync-check.md). The expected
  digests live in `crates/ekit-core/tests/golden/digests.txt`, read by both
  the golden test and the kit. `ekt_replay_digest_file` returns a replay's
  re-decided digest.
- **Lockstep and rollback.** `ekt_decisions_hash` (and `ekt_life_hash` for
  goals, plans and memory) checksums a tick's AI state in about a
  nanosecond a row (EKIT-AIHASH v1, integer-only, fixed forever), and
  `ekt_life_copy` snapshots the resident table for rollback without
  allocating. The demo `cargo run --release -p ekit-core --example
  lockstep` runs 4 peers that exchange only inputs through 10,000 ticks of
  a 200-unit battle with 0 desyncs, catches a 1 cm input bug on the exact
  tick (`--perturb`), and re-decides every rolled-back tick to the same bits
  (`--rollback`); CI diffs its per-tick hash logs across Linux and Windows.
  What to hash, what to snapshot, threading and float modes:
  [lockstep.md](lockstep.md).

A change that alters decisions must bump `DECISION_MATH_VERSION` and
re-record the golden battle (`EKT_WRITE_GOLDEN=1 cargo test -p ekit-core
--test golden`) and its line in `tests/golden/digests.txt`; see
`CONTRIBUTING.md`.

## Census populations

A population generated from a `.census` spec ([census.md](census.md)) is
also bit-identical everywhere for the same spec text and seed: integer
random streams (splitmix64), sampling from exactly specified operations and
the libm-free `dmath::exp64` / `dmath::ln64`, under the same IEEE-default
float modes. Golden digests in `crates/ekit-core/tests/census.rs` run on
every tier-1 target with the golden battles.

## Platform tiers

The determinism promise is tested per target, in tiers:

- **Tier 1**: CI re-decides the golden battles (`crates/ekit-core/tests/golden.rs`)
  on that target against the digests recorded on Linux x86_64, on every push.
- **Tier 2**: CI builds the CPU-only library (and the golden test binary) for
  that target on every push, but does not run it.
- **Tier 3**: expected to work (plain `std`, no platform code), not built in CI.

| Tier | Target | In CI |
| --- | --- | --- |
| 1 | `x86_64-unknown-linux-gnu` | all tests (GPU on lavapipe), golden battles, C examples |
| 1 | `aarch64-unknown-linux-gnu` | `ubuntu-24.04-arm`: CPU-only tests, golden battles in Rust and through the C ABI (`replay_check.c`), C examples |
| 1 | `wasm32-wasip1` | golden battles and the decision tests under wasmtime; a C program built with wasi-sdk against `libekt.a` re-decides them through the C ABI |
| 1 | `aarch64-apple-darwin` | all tests (Metal), golden battles, C examples |
| 1 | `x86_64-pc-windows-msvc` | all tests (DX12), golden battles, C examples (MSVC) |
| 2 | `wasm32-unknown-unknown` | `ekit-core` and the CPU-only `ekt.wasm` / `libekt.a` build |
| 2 | `aarch64-linux-android` | CPU-only `libekt.so` / `libekt.a` with the runner's NDK (API 24), the golden test binary, `replay_check.c` linked against `libekt.a`; not run (no emulator) |
| 2 | `aarch64-apple-ios` | CPU-only `libekt.a`, the golden test binary, `replay_check.c` linked with Xcode; not run. Like the macOS job it runs on merges to main or when asked (a `macos` label), and is non-blocking: macOS minutes on this account may run out |
| 3 | other 64-bit Linux, BSD, `x86_64-apple-darwin`, `aarch64-pc-windows-msvc`, `aarch64-apple-ios-sim`, `x86_64-linux-android`, `armv7-linux-androideabi`, `wasm32-unknown-emscripten` | expected to work |

Notes:

- **Only the CPU thinker is portable this way.** The GPU path (`gpu`
  feature) and the helper process are desktop-only (Windows, macOS, Linux),
  and GPU float sums are not part of the promise anyway.
- **WebAssembly and NaN bits.** WebAssembly fixes every float result bit
  for bit except the sign and payload of a NaN it generates, which it
  leaves open (x86 and ARM also disagree: `0xffc00000` against
  `0x7fc00000`). No decision branches on those bits: a NaN observation
  field takes the adapter's default before any arithmetic; every test on a
  score asks `is_finite` or compares, and a comparison with NaN is false
  whatever its bits; a row whose weighted sum overflows decides the
  supervisor's fallback with score `0.0`. The engine also writes one
  canonical NaN (`0x7fc00000`, `ekit_core::dmath::canonical_nan`) wherever
  it hands a NaN out (an overflowed row's `row_scores`; a decision score,
  defensively), so those bits match on every target too. Finite values are
  unchanged, so the golden digests did not move. A kept decision (failed
  row) is the game's own bits, copied, never computed.
- **wasm32-wasip1** has no threads: `ekt_thinker_create` with `threads` above
  1 fails there (`EKT_THREADS_PER_CORE`, one per core, gives 1). File loading works in the
  directories the host preopens. The C library is `libekt.a` (link it into
  a C or C++ game built with wasi-sdk) or `ekt.wasm` (a module exporting
  every `ekt_*` function, for a host that loads it).
- **wasm32-unknown-unknown** (browser, engine embedding without WASI) has no
  clock and no files: `measured_cpu_ns` reads 0, a time budget is not
  enforced (use fixed rows, as lockstep should anyway), and `*_load_file`
  fails; load brains and adapters from text or bytes. Decisions are the same.
- **Emscripten** (`wasm32-unknown-emscripten`) is tier 3: the same `std`
  code builds there, but CI does not install emsdk. The wasi-sdk route above
  is the tested one for C code compiled to WebAssembly.
- **Android and iOS** run the same aarch64 code generation as Linux ARM64
  and macOS ARM (tier 1), with the same exactly specified operations; the
  build is CPU-only (`--no-default-features`).
- **Host float modes and exception masks** are handled for x86_64, 32-bit
  x86 and AArch64 (above); on WebAssembly there are none to set.

## What the host must not do

The engine controls its own math; it cannot control what the host gives it
or how the host's process is set up.

- **Do not opt in to the wall-clock budget where you need repeatability.**
  Lockstep multiplayer and replays keep the fixed-rows default.
- **Do not use the GPU paths where you need repeatability.** Route
  lockstep and replayed decisions to the CPU thinker.
- **Send the same inputs.** The engine's result is a function of the rows,
  legal lists, targets, waypoints, the verb clock (`verb_age_pulses`,
  `prev_verb_id`), `last_verb_id`, `style_id`, `interrupt`, `variety_seed`
  and, on the life path, the resident table's state and pushed events. A
  game that computes those from its own non-deterministic float math (or
  from wall-clock time) will feed different inputs on different machines.
  Replays record the inputs, so a replay always re-decides exactly; lockstep
  needs the game's own inputs to agree.
- **Send a per-pulse `variety_seed` derived from the match seed** (for
  example a hash of the match seed and the pulse), not from a clock, and
  record it.
- **Keep the brain and adapter the same.** A replay log is bound to one
  brain and adapter pair; after a hot-swap, write it and start a new one.
- **Float modes are handled for you on x86_64, 32-bit x86 and AArch64.**
  Every decision call, on every worker thread, sets the IEEE defaults (no
  flush-to-zero, no denormals-are-zero, round-to-nearest, every float
  exception masked) and restores the host's control word and exception
  flags afterwards, so a host that sets FTZ/DAZ (x86 MXCSR) or FZ (Arm
  FPCR) for speed, or unmasks float exceptions to catch its own bugs, still
  gets the same decisions and no trap. On other architectures, leave the
  defaults on the thread that calls Fatelock.

## What this buys a game

- A replay from a player's PC reproduces on the developer's.
- Lockstep multiplayer can run the AI on every client.
- A recorded battle is a regression test: a changed weight shows up as the
  first differing row.
