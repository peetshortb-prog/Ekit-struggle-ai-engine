# The determinism contract

Ekit's central promise: **the same inputs give the same decisions, bit for
bit, on every machine.** This page says exactly what that covers, what it
does not, how it is tested, and what the game (the host) must not do to
keep it.

## What is bit-identical

For the **CPU decision path**, the same inputs give the same verb, target and
waypoint ids, the same scores and the same traces, bit for bit, on Windows,
macOS and Linux, x86_64 and ARM. "The CPU decision path" means every CPU
think call: `ekt_thinker_think_cpu`, `ekt_thinker_think_compact`,
`ekt_thinker_think_life`, `ekt_thinker_think_budget` in fixed-rows mode, the
same calls through the helper process (`ekt_remote_think_cpu`,
`ekt_remote_think_cpu_life`, `ekt_remote_think_budget` in fixed-rows mode),
`ekt_explain_row`, and replay checks.

Why it holds:

- **Only exactly specified math.** IEEE 754 fixes `+ - * /`, `sqrt` and
  conversions exactly but not `exp`, so the decision path never calls the
  platform's `exp`. Softmax and the logistic curve use the engine's own
  (`ekit_core::dmath::exp`, within 2 ulp, built from exact operations only).
- **The host's CPU float modes don't change it.** Game engines often switch
  a thread to flush-to-zero / denormals-are-zero (x86 MXCSR FTZ/DAZ, Arm
  FPCR FZ) or another rounding mode for speed, which changes results
  wherever a value is subnormal, so every decision call (and every worker
  thread) puts the IEEE defaults in place for the call and restores the
  host's modes on return (`ekit_core::fpenv`; a few cycles to read the
  register, a write only when the host's modes differ;
  `crates/ekit-core/tests/float_modes.rs` decides a battle built on a
  subnormal with the host modes on).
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

## What is not

- **The time-budgeted crowd filler.** Which NPCs a budgeted frame
  (`ekt_thinker_think_budget` with a `budget_ns`) reaches depends on the
  machine's speed. Each decision it makes is deterministic, but the set of
  rows decided in a frame is not. For lockstep or replays, use
  `ekt_crowd_set_fixed_rows`, not a time budget.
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
  field are measurements of this run on this machine.

## How it is tested

The promise is tested, not assumed.

- **Golden replays.** `crates/ekit-core/tests/golden.rs` holds a battle
  recorded once on Linux x86_64 (`tests/golden/battle.ekreplay`: every verb,
  every curve kind, two styles, interrupts, rows with nothing legal). CI
  re-decides it on Linux x86_64, macOS ARM and Windows x86_64 against one
  digest (an FNV-1a hash over every decision's bits). If any of them decides
  a single bit differently, the test fails and says where. CI also
  re-decides the older golden battles (`battle-format2.ekreplay`,
  `battle-format3.ekreplay`), so older replay formats keep working.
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
  Windows (MSVC).

A change that alters decisions must bump `DECISION_MATH_VERSION` and
re-record the golden battle (`EKT_WRITE_GOLDEN=1 cargo test -p ekit-core
--test golden`); see `CONTRIBUTING.md`.

## Platform tiers

| tier | platforms | what is checked |
|---|---|---|
| CI-tested | Linux x86_64 (GCC), macOS ARM64 (Clang), Windows x86_64 (MSVC) | full test suite, golden replays against one digest, C examples |
| expected to hold, not in CI | other x86_64 and AArch64 targets | same code and math; run `cargo test -p ekit-core --test golden` to check |
| no promise yet | 32-bit targets, other architectures, WebAssembly | untested |

## What the host must not do

The engine controls its own math; it cannot control what the host gives it
or how the host's process is set up.

- **Do not use a time budget where you need repeatability.** Lockstep
  multiplayer and replays need `ekt_crowd_set_fixed_rows`.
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
- **Float modes are handled for you on x86_64 and AArch64.** Every decision
  call, on every worker thread, sets the IEEE defaults (no flush-to-zero, no
  denormals-are-zero, round-to-nearest) and restores the host's modes
  afterwards, so a host that sets FTZ/DAZ (x86 MXCSR) or FZ (Arm FPCR) for
  speed still gets the same decisions. On other architectures, leave the
  defaults on the thread that calls Ekit.

## What this buys a game

- A replay from a player's PC reproduces on the developer's.
- Lockstep multiplayer can run the AI on every client.
- A recorded battle is a regression test: a changed weight shows up as the
  first differing row.
