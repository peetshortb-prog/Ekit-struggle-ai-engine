# Integration guide: the C API

For the programmer who wires Fatelock into a game or engine. If you have not run
a decision yet, do the [10-minute quickstart](quickstart.md) first. The brain
language itself is in the [designer guide](designer-guide.md); the exact
determinism promise in [determinism.md](determinism.md).

Everything here is the **stable CPU decision core** unless it sits under
[Experimental](#experimental-gpu-and-helper-process).

**If you read only one section.** A first integration needs these, in order:

- [1. Build and link](#1-build-and-link): the archives, the header, what to link.
- [2. Conventions of the C API](#2-conventions-of-the-c-api): status codes, errors, handles.
- [3. The decision loop](#3-the-decision-loop): one `ekt_think` call per tick, with
  [rows in](#rows-in-ektnpccandidates) and [decisions out](#decisions-out-ektdecision).
- [4. Threading](#4-threading): which handles may be shared between threads.
- [7. Replays and training logs](#7-replays-and-training-logs): record calls so a bug report replays on your PC.
- [9. Stability: C ABI 1](#9-stability-c-abi-1): what will not change.

## 1. Build and link

Each tagged release attaches prebuilt archives per platform (Windows, macOS,
Linux x86_64 and ARM64): `ekit-<tag>-<os>.zip` (full `ekt` library, the
`ekt-host` helper, `include/ekt.h`, the C examples and the sample brains)
and `ekit-<tag>-<os>-cpu.zip` (the CPU-only library and the same header).
Android (`android-arm64`), iOS (`ios-arm64`), `wasm32-wasip1` and
`wasm32-unknown-unknown` get the CPU-only archive only (see the
[platform tiers](determinism.md#platform-tiers)).
Use it from any language that can call C: `#include "ekt.h"`, link `libekt`
(`ekt.dll` on Windows).

From source (Rust 1.88 or later):

```sh
cargo build -p ekit-ffi --release                          # CPU-only library (the default)
cargo build -p ekit-ffi --release --features gpu,remote    # full: + GPU, + helper client
cargo build -p ekit-remote --release                       # the ekt-host helper binary
```

Both put `libekt.a` / `libekt.so` (`libekt.dylib`, `ekt.lib` / `ekt.dll`) in
`target/release/`. Linking the static library on Linux:

```sh
cc -std=c99 -I crates/ekit-ffi/include game.c target/release/libekt.a -lpthread -ldl -lm
```

### The CPU-only build

The CPU thinker, brains, adapters, curves, hot-swap, crowd, goals, replay
and the trainer need no GPU and no `wgpu`. The features:

- `ekit-core`: feature `gpu` (off by default). `cargo build -p ekit-core` is
  the CPU-only engine: a handful of small crates, no shader compiler, nothing
  that needs a device. `--features gpu` adds the headless context, the fixed
  ring, the graph executor and the GPU thinker. The option and report types
  (`RingConfig`, `EngineOptions`, `TickCostModel`, ...) stay in both builds.
- `ekit-ffi`: features `gpu` and `remote`, both **off** by default (they
  are experimental, see [api-1.0.md](api-1.0.md#cargo-features)); the
  default build is the CPU-only library plus `alloc-hooks`, and
  `--no-default-features` drops `alloc-hooks` too. Every build has the
  **same header and the same 248 symbols**; a GPU entry point then returns `EKT_STATUS_UNSUPPORTED`
  with `ekt_last_error_message` saying "built without GPU support", and a
  `ekt_remote_*` entry point returns `EKT_STATUS_UNSUPPORTED` too. A C
  program links against either library without changing a line.
- `ekit-remote`: feature `gpu` (on by default); the helper is still built
  with the GPU engine for now.

CI builds and tests the CPU-only configuration on every push (`cpu_only`
job) and checks that `ekit-core` alone pulls no GPU crate.

### Consoles

`--no-default-features --features console --profile console` is the
console static library: CPU-only, `panic = "abort"`, no OS clock. With it
come the hooks a console title needs: `ekt_set_allocator` (every heap
allocation through the game's allocator, set once before anything else),
`ekt_memory_stats`, `ekt_set_log_callback` / `ekt_set_log_level` (the
library prints nothing, ever), `ekt_set_clock`, and buffer twins of every
path call (`ekt_replay_write_memory`, `ekt_replay_check_memory`,
`ekt_train_write_memory`, `ekt_train_memory`). They work in every build.
See [consoles.md](consoles.md): threads, files, time, panics, stack, and
how to build for a console target.

## 2. Conventions of the C API

These hold for every function and are repeated at the top of `ekt.h`:

- **Status.** Every function that can fail returns an `EktStatus`;
  `EKT_STATUS_OK` (0) is success. Treat a code you do not know as an error
  (`EktStatus` is 32 bits on every compiler: it has a never-returned
  `EKT_STATUS_RESERVED_MAX = 0x7fffffff`). `ekt_status_str` names a code.
- **Errors.** On failure a UTF-8 message is kept per thread; read it with
  `ekt_last_error_message(buf, len)` right after the failing call. Brain and
  adapter errors name the line: `brain line 29: unknown feature 'mana'`.
- **Handles.** Created by `*_create` / `*_load*`, released by `*_destroy`.
  Destroying NULL is a no-op; use after destroy is undefined behaviour.
- **Ownership.** The library never keeps a pointer you passed after the call
  returns, and never frees your memory.
- **Panics.** Every entry point runs inside `catch_unwind`; a panic comes
  back as `EKT_STATUS_PANIC` and never unwinds into C. Op codes and status
  values from C are taken as integers, so out-of-range values are rejected
  rather than causing UB.
- **Booleans** are `uint32_t` (0 or 1) everywhere. Text inputs are
  `const char *`.
- **Version check.** At startup, check
  `ekt_abi_version() == EKT_ABI_VERSION`.
- **Start structs from zero.** Fill option structs with their `*_default`
  function or `= {0}` / `memset`, then set the fields you need. Reserved
  words must be 0; setting fields one by one on an uninitialised struct
  fails, which is the point.

## 3. The decision loop

```c
/* Every call that can fail returns an EktStatus; stop at the first error. */
#define CHECK(expr)                                                     \
    do {                                                                \
        EktStatus s_ = (expr);                                          \
        if (s_ != EKT_STATUS_OK) {                                      \
            char msg_[256];                                             \
            ekt_last_error_message(msg_, sizeof msg_);                  \
            fprintf(stderr, "%s failed: %s (%s)\n", #expr,              \
                    ekt_status_str((int32_t)s_), msg_);                 \
            return 1;                                                   \
        }                                                               \
    } while (0)

EktBrain *brain; EktAdapter *adapter; EktThinker *thinker;
CHECK(ekt_brain_load_file("soldier.brain", &brain));
CHECK(ekt_adapter_load_file("soldier.adapter", brain, &adapter));
CHECK(ekt_thinker_create(brain, 512, 32, 1, &thinker));  /* max_batch, max_trace, 1 thread */
/* each frame: fill rows and candidates, then */
EktThinkArgs a;
memset(&a, 0, sizeof a);              /* every option off */
a.struct_size = sizeof a;
a.batch_rows = n;
a.brain = brain;
a.adapter = adapter;
a.inputs = rows;                      /* n * fields raw game floats */
a.row_stride = fields;
a.npcs = candidates;
a.out_decisions = fresh;
a.out_traces = traces;
a.max_traces_out = 32;
a.out_report = &report;
a.state_version = state_version;
CHECK(ekt_think(thinker, &a));
/* OK means the call ran; a row can still fail alone and keep its last decision. */
if (report.rows_failed + report.rows_nonfinite == a.batch_rows) return 1;  /* none decided */
CHECK(ekt_decisions_apply(&report, state_version, fresh, live, n));
```

Here `rows` is an `EktTensorView` over `n * fields` raw game floats (or
features), `candidates` an array of `n` `EktNpcCandidates`, `fresh` and
`live` arrays of `n` `EktDecision`. `ekt_think` is the one think call of the
1.0 core: everything is in `EktThinkArgs`, which starts with `struct_size`
so it can grow; any field left 0 or NULL is an option left off. The options
(life table, candidate scoring, action outcomes, fixed-point rows, the why
snapshot) are below and in [api-1.0.md](api-1.0.md#ekt_think-one-call-an-args-struct-that-can-grow);
`crates/ekit-ffi/examples/c/think_args.c` uses each of them, and
`core_smoke.c` the plain call. The older `ekt_thinker_think_cpu` (same
arguments as the fields above) and `ekt_thinker_think_life` are deprecated
wrappers over the same path; `crates/ekit-ffi/examples/c/think_cpu.c`, the
long walk-through run in CI on all three platforms, still uses them.

**Options of `ekt_think`.**

- **Life:** `life`, `residents` (one resident index per row) and `pulse`
  (section on goals below): what `ekt_thinker_think_life` did.
- **Candidate scoring** (an EQS-style query): instead of the 32 target
  slots, give each row a run of `EktCandidate`s (`candidate_runs[r] =
  {first, count}` into one flat `candidate_list`, up to
  `EKT_MAX_RUN_CANDIDATES` per row). Each candidate has your `id`, an
  optional `action_id` (only that verb may pick it; `EKT_NO_ID` for any),
  your own `score` and its `features` in the brain's `target_features`
  order. The brain's `target` lines (with their curves) score every
  candidate for every legal verb with the same terms as target slots (the
  squad target hysteresis of slots does not apply: `ekt_think` has no
  squad); the decision's `target_id` is the winner's `id` and
  `out_candidate[r]` (optional) its index in the run. **Ties go to the
  first candidate in run order**, so the order of a run is part of the
  input: build every run in a deterministic order, by a stable id, never
  by pointer, spawn or hash-map iteration order, or two machines can pick
  different winners:

  ```c
  /* Cover spots gathered from a spatial query, in whatever order it gives. */
  qsort(spots, n_spots, sizeof spots[0], by_stable_id);
  for (i = 0; i < n_spots; i++) list[at + i] = spots[i].candidate;
  runs[r].first = at; runs[r].count = n_spots; at += n_spots;
  ```
- **Action outcomes:** `outcomes[r]` is `EKT_OUTCOME_RUNNING`,
  `_SUCCEEDED` or `_FAILED` for the action the NPC is doing
  (`last_verb_id`), as your behaviour tree, StateTree task or animation
  reports it. Succeeded or failed ends that verb this pulse: `min_commit`
  stops holding it, no switch cost or keep bonus applies, and its
  `cooldown` starts. A failed verb is also not legal **for that one pulse**
  unless it is the only one; the next pulse it is legal again, so an NPC
  whose action keeps failing can alternate between it and something else.
  Give such verbs a `cooldown` in the brain (it starts when the outcome
  ends the verb), or keep it out of the legal list yourself for a while.
  `0` (`EKT_OUTCOME_NONE`) is the old behaviour; a code above 3 fails the
  row.
- **Fixed-point rows:** a game that keeps its numbers in fixed point sets
  `input_format = EKT_INPUT_Q16_16` (`int32_t`) or `EKT_INPUT_Q48_16`
  (`int64_t`, Photon Quantum's `FP.RawValue`), points `fixed_inputs` at the
  rows (`fixed_input_len` values) and leaves `inputs` empty. Each value is
  rounded to the nearest float (ties to even) and scaled by 2^-16: exact for
  values up to 256 in magnitude; above that it is the nearest float (24
  significant bits, so steps of 2^-15 up to 512, 2^-14 up to 1024, and so
  on), never clamped. Either way the same bits on every machine.
- **Why:** `out_why` (one `EktWhy` per row, `why_size = sizeof(EktWhy)`
  as you compiled it; the library writes that version)
  receives the top 4 verbs with probability and logit split into bias,
  target, switch cost, mode bias and the rest; each verb's largest feature
  or consideration terms; every veto that fired and its kind (mode, routine,
  consider, `min_commit`, `cooldown`, failed outcome); mode, style and
  reason. Fixed size and allocation-free: draw it in an in-game debugger
  every tick. Each verb names its `action` line by `rule_id` (no span);
  each term and veto names its brain line: `rule_id`, line and column
  (`ekt_brain_rule_span` gives the file; rule ids are valid only with the
  brain hash of the brain that produced them).
- **Splitting a batch:** `ekt_think_range(thinker, &a, first_row,
  row_count)` decides one range of the same args. Give each worker its own
  thinker and its own copy of the args (with its own `out_report` /
  `out_traces`); workers may run at the same time on disjoint ranges of the
  same output arrays, and any split, in any order, writes the same bits as
  one call. A life batch is decided by one `ekt_think`.
- **Threads:** a thinker created with worker threads splits an
  `ekt_think` call across them only when no option is set (the report says
  `used_threads = 1`). A call with candidates, outcomes, fixed-point rows,
  why or life runs on the calling thread today: to spread it, split it with
  `ekt_think_range`, one thinker per worker.
- **Replays:** after `ekt_think` returns, record the call from the same
  args with `ekt_replay_record_think(log, &args, before, modes_or_NULL,
  life_before_or_NULL)` (`before`: a copy of `out_decisions` taken before
  the call; `life_before`: `ekt_life_save_rows` before a life call). It
  stores every option (candidates, outcomes, the chosen candidates,
  fixed-point rows as their integers, the checks flag) in replay format 12,
  and `ekt_replay_check_file` re-decides it bit for bit, the chosen
  candidates too. A call without options is stored as before and keeps
  the older format. `ekt_replay_record` / `ekt_replay_record_life` refuse
  a call whose report has `think_options` set (they have no room for
  them). The why snapshot is not recorded (it changes no decision).
  `args->adapter` must be the replay's adapter (`EKT_STATUS_INVALID_ARGUMENT`
  otherwise). A batch split with `ekt_think_range` is recorded once,
  whole, after the last range returned:

  ```c
  EktDecision before[N];  /* copy of out_decisions before the first range */
  EktThinkReport parts[W], sum = {0};
  /* ... each worker w: its copy of `a` with out_report = &parts[w],
     ekt_think_range(thinker[w], &copy, first[w], count[w]) ... */
  for (int w = 0; w < W; w++) {
      sum.rows_processed += parts[w].rows_processed;
      sum.rows_failed    += parts[w].rows_failed;
      sum.rows_no_legal  += parts[w].rows_no_legal;
      sum.rows_nonfinite += parts[w].rows_nonfinite;
  }
  sum.state_version = parts[0].state_version;
  sum.think_options = parts[0].think_options;
  a.out_report = &sum;  /* the whole batch's args, as the ranges read them */
  ekt_replay_record_think(log, &a, before, NULL, NULL);
  ```

  For `modes`, gather each worker's `ekt_thinker_modes` (its range's rows,
  from index 0) into the batch's slots `first[w]..`.

**At load** (off the frame): `ekt_brain_load_file`, `ekt_adapter_load_file`,
`ekt_brain_lint` (log what it says; section 13 of the designer guide), and
look ids up by name, never by position: `ekt_brain_verb_id`,
`ekt_brain_target_feature_id`, `ekt_brain_style_id`, `ekt_brain_goal_id`,
`ekt_brain_event_id`, `ekt_brain_feature_id`. `ekt_brain_name_count(brain,
EKT_NAME_VERB, &n)` and `ekt_brain_name(brain, EKT_NAME_VERB, action_id, buf,
len, &out_len)` list a brain's verbs, features, styles, target features,
events, goals or input columns (`EKT_NAME_*`) by index, so a binding can show
`flank` for a decision's `action_id` and build its menus from the brain
itself. `ekt_brain_check_file` / `ekt_adapter_check_file` check a file without
keeping it (`EKT_STATUS_INVALID_ARGUMENT` and a line-numbered message).

### Rows in: `EktNpcCandidates`

Per NPC the game fills: `npc_id`; its legal list (`legal_verbs`,
`legal_count`, brain ids from `ekt_brain_verb_id`, up to 64); up to 32
nominated targets (`target_ids`, `target_scores`, `target_features`, each
with up to 4 features, feature `k` of slot `t` at
`t * EKT_MAX_TARGET_FEATURES + k`, and the `target_mask` bits); up to 8
waypoints (`waypoint_ids`, `waypoint_costs`, `waypoint_mask`);
`last_verb_id` (the verb it is doing, `EKT_NO_ID` if none); the verb clock
`verb_age_pulses` (pulses on `last_verb_id`, `0` the pulse it started) and
`prev_verb_id` (the verb before it, `EKT_NO_ID` if none), read only by
brains with `min_commit` / `cooldown`; `interrupt`; `style_id`;
`variety_seed` (0 keeps the best verb); and `trace_sample`. Only the set
bits of `target_mask` are visited, so a row with 3 targets costs what it
did. The row struct is 1,156 bytes; for many NPCs with few targets, use
compact rows (below).

**What a call reads from a row.** For row `r`: its `row_stride` input
values from `inputs` (the adapter turns its fields into the brain's
features; without an adapter the row is the features); from its
`EktNpcCandidates`, the target slots whose `target_mask` bit is set (id,
score and features), the waypoint slots whose `waypoint_mask` bit is set,
the first `legal_count` legal verbs, `last_verb_id`, `prev_verb_id`,
`verb_age_pulses`, `interrupt`, `style_id`, `mode_id`, `mode_age_pulses`,
`variety_seed`, `trace_sample`, `npc_id` (the checks, the variety draw,
traces and why) and the reserved words (which must be 0). `goal_id`,
`plan_step` and `goal_age_pulses` are only copied into the trace; on the
life path the resident table holds the goal. Its `out_decisions[r]` is
read only when the row keeps its last decision (a failed row, or no legal
verb). The options' arrays are read at `r` too (`candidate_runs[r]` and its
run, `outcomes[r]`, `residents[r]`). Nothing else: a row's decision does
not depend on any other row, except through the life table (below).

**The rows are yours.** Every array is caller-owned and read only during
the call; the library keeps no pointer to it afterwards. Keep one row
array per population and update the rows in place between calls: only the
values matter, never the address or how the array was filled.

**What `EKT_THINK_UNCHECKED` gives up.** The flag turns off the two checks
of `ekt_think` (`npc_id` order, advancing tick); it changes no decision of
a correct call and saves only the check itself. What goes unnoticed
instead:
- *A repeated or rewound tick.* A resent frame, or a loaded save on the
  same thinker, decides without a refusal. On the life path the goal clock
  and deadlines run on `pulse`, so a pulse that goes back or repeats
  changes what the residents do next, and a replay of the match will not
  match the run.
- *Rows out of order or listed twice.* Without a life table each row is
  decided from its own values only (the variety draw is seeded from
  `variety_seed` and `npc_id`, not the row's position), so order changes
  no row's decision; but two peers that fill rows in different orders hash
  different decision arrays and report a desync that is only an ordering
  bug, and an NPC listed twice gets two independent decisions. With a life
  table the order is part of the result: a resident in two rows of one
  call is decided twice, and its second row sees the goal pass of the
  first (`CpuThinker::think_life` in `crates/ekit-core/src/thinker.rs`), so
  which row comes first changes its goal, plan and decision.

Keep the checks on unless a profile shows the check itself matters; go back
in time on purpose with `EKT_THINK_RESET_TICK` or `ekt_restore` instead
([api-1.0.md](api-1.0.md)).

**Compact rows.** `EktNpcCandidates` is fixed-size (32 target slots with
their features, 8 waypoints, 64 legal verbs: 1,156 bytes) so a game can fill
an array without allocating. Most NPCs nominate a few targets, so
`ekt_thinker_think_compact` takes the batch as four flat arrays instead: one
96-byte `EktCompactRow` per NPC (the scalar fields, and where its runs
start), then every row's `EktCompactTarget`s (24 bytes),
`EktCompactWaypoint`s (8 bytes) and legal verbs back to back. An NPC with 3
targets, 2 waypoints and 6 legal verbs is 208 bytes; every listed target and
waypoint is legal. It decides bit for bit as the same rows in full, with or
without a life table (`life` NULL is the plain call). A run past its array
or over its limit fails the call before anything is decided. The first
compact call on a thinker allocates its expansion buffer once. Rust:
`ekit_core::compact::expand` writes the full rows.

### Decisions out: `EktDecision`

`ekt_think` returns `verb_id`, `action_id`, `target_id`,
`waypoint_id` and `score` per NPC. `verb_id` is the index into that row's
legal list (`action_id` is the brain's id), so a verb the game did not send
cannot come back. Every legal verb is scored against every legal target,
and each verb aims at its own best target. `score` is the chosen verb's share
among the legal verbs. `EktDecision` (5 words, in every hot array) is frozen
as it is.

- **No legal option.** A row with no legal verb keeps its last decision
  (`rows_no_legal`). A target or waypoint slot with nothing legal returns
  `EKT_NO_ID`. A failed row (wrong length, infinite value, unknown style,
  NaN parameter) keeps its last decision (`rows_failed`).
- **Why a row failed.** `EktThinkArgs::out_row_status` (one `uint32_t`
  per row, NULL for off) receives, from the same call, every row's
  `EktRowStatus` code (the experimental `ekt_thinker_row_status` reads the
  same codes for the last call): bad observation, reserved word set,
  `legal_count` above 64, unknown mode or style (these fail the row), a
  legal verb id outside the brain (decided; the id is ignored) or no legal
  verb. `ekt_thinker_first_bad_row` names the first bad one. With
  `EKT_THINK_STRICT` in `flags` a call with a bad row decides nothing and
  returns `EKT_STATUS_BAD_ROW`, naming that row and its `npc_id`
  (`ekt_thinker_set_strict(thinker, 1)`, experimental, does it for every
  call with `EKT_STATUS_INVALID_ARGUMENT`); use it in development builds
  to catch mistakes early.
- **Stale results.** The call takes the game's `state_version` and echoes it
  in the report. `ekt_decisions_apply` copies the result into the live
  decisions only while the versions still match; otherwise it returns
  `EKT_STATUS_STALE_STATE`.
- **Trace.** Sampled rows only (`trace_sample`), into a buffer sized at
  create (`max_trace`). Each record names the feature that moved the score
  most against the runner-up (`EKT_NO_ID` when the action's bias decided),
  the style that scored the row and the supervisor's reason
  (`EKT_TRACE_REASON_*`, for example `MASKED`, `VARIED`, `RESUMED_GOAL`).
- **Explain a row.** `ekt_explain_row` (Rust:
  `ekit_core::explain::explain_row`) answers "why did this NPC do that?" for
  one row: per verb the bias, every feature or curve term (value x weight),
  the best target's term, the goal and `remember` terms (with a life table,
  which it does not change), the switch cost or keep bonus, the `consider`
  factor, any `min_commit` / `cooldown` veto, the logit they add up to and
  the engine's probability, plus the decision and the supervisor's reason.
  It runs the real CPU thinker on that row, so the probability and decision
  are exactly the engine's; the terms add up to the logit within float
  rounding. Works with any thinker setup (threads, life); one-layer (text)
  brains only. A tools call: it allocates. `think_cpu.c` prints one.
- **Score bars.** `ekt_thinker_row_scores(thinker, row, out, max, &n)` gives
  every verb's softmax score behind a row of the last call (one-thread
  thinkers), so a trace viewer can draw why one verb won over the others.
- The report carries the CPU time the call measured (`measured_cpu_ns`).
  No GPU, no network, and no heap allocation per call
  (`crates/ekit-core/tests/thinker_alloc.rs`).

## 4. Threading

`ekt_thinker_create(brain, max_batch, max_trace, threads, &thinker)` splits
each plain `ekt_think` batch over `threads` threads: `0` and `1` are the
calling thread alone, `2` to `64` that many, `EKT_THREADS_PER_CORE` one per
core (at most 64). The extra threads are started once, at create, and park
between calls: a think call wakes them and waits for them, but never starts
a thread and never allocates. Batches under 512 rows stay on the calling
thread. Decisions, report and traces are bit for bit what one thread gives
(`crates/ekit-core/tests/thinker_threads.rs`). `ekt_thinker_think_life`
always runs on the calling thread. If the game forbids a library's own
threads, pass `0` or `1`: no thread is started (before 1.0, `0` meant one
per core: see the changelog). `ekt_thinker_threads` says how many
a thinker has. On a 2-core test machine 2 threads cut ns/row by about
40-45% at 8192 rows (`cargo run --release -p ekit-core --example
think_bench`); `MEASUREMENTS.md` has 5-core numbers.

Handles are not internally synchronised. A handle may be created on one
thread and used on another, but never from two threads at once: give each
thread its own thinker. An `EktBrain` or `EktAdapter` is read-only once
loaded and may be shared by thinkers on several threads.

**With your own job system.** Create one thinker per worker with `threads =
1`, split the rows into chunks, and let each worker think its chunk with
its own thinker and its own slice of the candidates and decision arrays.
Every row decides independently, so the decisions are the same bits as one
batch; only the reports are per chunk.

## 5. Budgets and crowds

### Bounding a frame (1.0 core)

`ekt_think` has no per-frame cap and reads no clock: a call costs what its
rows cost. To bound a frame, decide fewer rows per frame. Keep the whole
population in one set of args and a cursor of your own (the next row to
decide; it is game state, so a rollback game saves it with the frame), and
each frame call `ekt_think_range` for the next `rows_per_frame` rows from
the cursor, in two calls when the slice wraps past the end:

```c
uint32_t left = rows_per_frame;
while (left > 0) {
    uint32_t first = cursor, count = min(n - first, left);
    ekt_think_range(thinker, &a, first, count);  /* a: the whole batch */
    left -= count;
    cursor = (first + count) % n;
}
```

- **The tick is the frame.** `state_version` advances every frame; the two
  calls of a wrapping frame share it (a range call accepts the tick of the
  last call, so one frame's ranges may share a thinker). The checks stay
  on: each range checks its rows' `npc_id` order and the row before them.
- **Same bits as a whole batch.** A row decided this frame gets the bits a
  call over the whole batch would write this frame (decision, row status,
  why snapshot); a row outside the slice keeps its decision. Tested across
  25 frames with checks on, the cursor wrapping
  (`crates/ekit-ffi/tests/think_args.rs`,
  `cross_tick_range_slicing_decides_as_whole_batches`), and shown in C by
  `examples/c/frame_budget.c` (`ekt_core.h` only).
- **Sizing.** The thinker is created for the slice (`max_batch =
  rows_per_frame`), not for the population. Pick `rows_per_frame =
  budget_ns / worst_ns_per_row` with the worst cost of a row of your
  brain's shape on your hardware: `cargo run --release -p ekit-core
  --example frame_cost` prints the median and the slowest slice per shape
  ([MEASUREMENTS.md](../MEASUREMENTS.md) section 1.5 has one machine's
  numbers). Which NPC is decided on which frame depends only on the frame
  number, so every lockstep peer slices the same way.
- **A life batch is sliced as sub-batches.** `ekt_think_range` refuses a
  life table (residents share one table). Slice a life batch by giving each
  `ekt_think` call a sub-batch (its rows and their `residents`) with a
  `pulse` that advances on every call, as the tick check requires: for
  example one sub-batch per frame with `pulse` = the frame number. Goal
  deadlines and the goal clock count those pulses.

The rest of this section is experimental (`ekt_experimental.h`): a crowd
cursor that the library keeps, a wall-clock budget, priorities, shares and
squads.

- **Frame budget.** `ekt_crowd_create(population, &crowd)` makes a
  round-robin cursor over a population of any size (no cap: the population
  is whatever the game sized its arrays for). Each frame
  `ekt_thinker_think_budget(thinker, brain, crowd, budget_ns, ...)` decides
  the next NPCs, starting where the last frame stopped, and returns; NPCs it
  did not reach keep their last decision. By default a frame decides a fixed
  256 NPCs (see "Fixed rows" below). Opting in to the wall-clock budget with
  `ekt_crowd_set_fixed_rows(crowd, 0)` decides as many NPCs as fit in
  `budget_ns` instead: the row cap adapts from measured time (an overrun
  shrinks the next frame's cap, an early finish raises it), within a frame
  the filler stops before a chunk that would not fit, and the report's
  `wall_clock` is 1 (not repeatable). A frame always moves at least one NPC and splits its
  rows into thinker calls of at most `max_batch` (so worker threads apply).
  `ekt_budget_apply` copies only the frame's rows into the live table, and
  only at the frame's `state_version`. Several roles share one frame budget
  by subtracting each report's `spent_ns` before the next role's call.
  `ekt_crowd_state` reports the row cap, ns per row and overruns. No
  allocation per frame (`crates/ekit-core/tests/thinker_alloc.rs`);
  `crates/ekit-core/tests/crowd.rs` shows a round-robin walk deciding exactly
  what one big batch decides.
- **Fixed rows (repeatable, the default).** A new crowd decides exactly
  `min(256, population)` NPCs per frame; `ekt_crowd_set_fixed_rows(crowd,
  n)` changes the count. Frames ignore time, so a strategy game's daily
  pulse is repeatable (which NPCs a wall-clock frame reaches depends on
  timing). `ekt_crowd_seek` moves the cursor. Keep this for lockstep and
  replays.
- **Priority and starvation.** `ekt_crowd_create_prioritized(population,
  max_rows, row_stride, &crowd)` replaces the round-robin walk: the game sets
  each NPC's priority (`ekt_crowd_set_priority` / `ekt_crowd_set_priorities`;
  camera, combat, quest, in its own units) and each frame the filler decides
  the rows with the highest `priority + starvation_boost *
  frames_since_think`, most important first. The age term
  (`ekt_crowd_set_starvation_boost`, default 1.0 per frame) guarantees the
  same near NPCs cannot eat every frame: a waiting NPC's score grows until it
  is reached, within about `(highest priority - its own) / boost` frames
  (priorities within ~2^24 boost units of each other); boost `0` is pure
  priority order. The chosen rows are gathered into a scratch sized at
  creation (no allocation per frame), their decisions scattered back, and the
  frame is applied with `ekt_budget_apply_rows` + `ekt_crowd_decided_rows`
  (the contiguous `ekt_budget_apply` refuses a priority frame: `first_row`
  is `UINT32_MAX`). Same priorities, same ages, same rows, so fixed-rows
  mode stays repeatable; ties break by lower index.
  `ekt_thinker_think_budget` and `ekt_remote_think_budget` take the cursor
  unchanged (`crates/ekit-core/tests/crowd.rs`: 100 NPCs, 10 per frame, 10
  in the camera at priority 100: the camera owns 191 of 200 frames and the
  longest wait is 110 frames; the remote test shows the same rows and bits
  through the host).
- **Budget shares.** Several brains share one tick budget; combat brains get
  a larger share than ambient brains, and the split is data.
  `ekt_shares_load_text("combat 3\nambient 1")` (or `ekt_shares_create` from
  numbers) holds one weight per brain; `ekt_shares_id` looks a name up. Each
  frame: `ekt_shares_begin(frame_ns)`, then per brain in order
  `ekt_shares_slice` (its nanoseconds: its share of what is left, so time an
  early brain did not use flows to the later ones and an overrun shrinks
  their slices instead of the frame), that brain's
  `ekt_thinker_think_budget` with the slice, and `ekt_shares_spent` with the
  report's `spent_ns`; a slice of `0` means the frame is used up and the
  brain sits it out. `ekt_shares_report` says where the frame stands.
  Allocates at creation only (`crates/ekit-core/src/shares.rs`,
  `tests/crowd.rs`).
- **Squad followers.** `ekt_squads_create(population, &squads)` and
  `ekt_squads_set_leader(squads, follower, leader)`: a follower copies its
  leader's verb, target, waypoint and score (`ekt_squads_apply` after the
  leaders have decided) and takes no row of thinking, on the CPU or the GPU,
  so the visible crowd can be larger than the think list. A follower copies
  only an action in its own legal list (`verb_id` re-indexed into that
  list); otherwise it keeps its last decision. No chains: a leader is never a
  follower. Sized at create, never grows, allocates nothing per call. Give
  the think list (or the crowd cursor's population) the leaders and
  independents; a leader other than `EKT_NO_ID` from `ekt_squads_leader_of`
  marks a row to skip.
- **Squad coordination (tokens, roles, target hysteresis).** A brain with
  `token`, `role` or `target_*` lines (designer guide, "Squads") is decided
  with `ekt_thinker_think_squad`: `ekt_thinker_think_cpu`'s arguments plus
  `squad_rows`, one `EktSquadRow` per row that the game keeps per NPC beside
  its `EktDecision` and passes back every pulse. Start each with
  `ekt_squad_row_default(squad_id, &row)` (a zeroed row is not the
  default), set `squad_id` to group rows into squads, and read back
  `role_id`, `token_id` and `target_id` (names via `EKT_NAME_ROLE` /
  `EKT_NAME_TOKEN`). Put a whole squad (and every NPC competing for a
  pool) in one call: tokens and roles are shared out within the batch. Row
  order does not matter; `npc_id`s must be distinct within a batch. Runs
  on the caller's thread, allocates nothing. Record it with
  `ekt_replay_record_squad` (squad rows before and after) so
  `ekt_replay_check_file` re-decides it. Other think calls ignore the
  squad lines.

## 6. Life: goals, plans and memory

`goal` blocks, plans and `remember` lines (see the designer guide) are read
only on the life path. `ekt_life_create(max_residents, &life)` makes the
fixed resident table (goal, goal target, plan, progress, age, deadline, last
8 events), sized from the game's own RAM budget; nothing grows after create.
`ekt_thinker_think_life(thinker, brain, life, residents, pulse,
state_version, adapter, ...)` runs the due goal clock, adds `goal_weight *
advance` to each verb, and advances the goal and plan. `ekt_life_push_event`
adds an event to a resident's memory (last `EKT_MEMORY_LEN` = 8 kept),
`ekt_life_info` reads a resident (`EktResidentInfo`: goal, plan padded with
`EKT_NO_ID` past the brain's `plan_len`, plan step, progress, memory),
`ekt_life_clear` resets one. `ekt_brain_plan_len` reads a brain's plan
length; `EKT_PLAN_LEN` (8) is the storage. CPU only, deterministic, always on
the calling thread, no allocation per call (`crates/ekit-core/tests/life.rs`).
The engine does not invent biography: memory only holds events the game
pushed.

### Routines: schedules, needs and orders

A brain with `need`, `issue`, `when order` or `ignore_orders` lines
(designer guide section 11) is decided with
`ekt_thinker_think_routine(thinker, brain, routine_rows, board, pulse,
state_version, adapter, raw, row_stride, candidates, batch_rows,
out_decisions, out_traces, max_traces, &report)`: `ekt_thinker_think_cpu`
plus one `EktRoutineRow` (80 bytes) per row, in/out, and an order board.
The game owns both, the way it owns the decisions:

```c
EktRoutineRow rows[N];
for (int i = 0; i < N; i++) {
    ekt_routine_row_default(&rows[i]);    /* needs 0, no groups */
    rows[i].group_id = squad_of(i);       /* whose orders it follows */
    rows[i].lead_group_id = commands(i);  /* the group it orders, or EKT_NO_ID */
}
EktOrderBoard *board;
ekt_order_board_create(num_groups, &board);
/* every pulse, the same rows back: */
ekt_thinker_think_routine(th, brain, rows, board, pulse, pulse, adapter, raw, stride,
                          cands, N, decisions, NULL, 0, &report);
```

`rows[i].needs` come back stepped (save them with the NPC);
`block_id`, `order_code`, `order_issuer`, `order_ignored` and
`issued_code` say what the schedule and the orders did. Orders posted in a
call are visible from the next pulse on, so the rows may come in any
order and in any number of calls per pulse; one board per chain of
command (or per side), used from one thread. `ekt_order_board_slots` /
`ekt_order_board_set` save and restore it, `ekt_order_code(name)` gives an
order's code (FNV-1a of its name). A row fails (keeps its decision and
its needs) for a non-zero reserved word, a need outside `[0, 1]` or a
group past the board. The call runs on the caller's thread and allocates
nothing. A schedule alone needs none of this: it is pure features and
works on every think call. `ekt_lint_orders(brains, n, ...)` checks the
brains of one chain together.

## 7. Replays and training logs

**How big is a recording.** The log's ring holds each call as plain
rows, as it always did: recording copies the call (about 1.4 ms a tick at
10,000 rows on a busy laptop, nothing allocated) and a 1 GiB ring holds 88
ticks of 10,000 units. `ekt_replay_create` allocates and zero-fills the
whole ring at once, so `capacity_bytes` is committed memory from the
start (a 1 GiB ring: about 1 GiB and 0.2 s at create), whatever the ring
holds yet. Bytes in the ring per row per recorded call:

| Part of a recorded row | Bytes |
|---|---:|
| candidates and the decisions before and after (every record) | 1,196 |
| raw inputs, F32 or Q16.16 | 4 a field (5 fields: 20) |
| raw inputs, Q48.16 | 8 a field |
| modes (`ekt_replay_record_modes`, or a think call with modes) | 16 |
| squad state before and after | 48 |
| routine rows before and after (and their modes) | 160 (+16) |
| life call: resident and its state before and after | 364 |
| candidate list (think call): a run, and each candidate | 8, and 32 each |
| outcomes, chosen candidate (think call) | 4 each |
| a perception record, per perceived input | 968 |

plus 64 bytes a call (its header and report; 88 for a think record). So
a plain 5-field row is 1,216 bytes and a life row with Q16.16 inputs about 1,580. Size the ring
as `ticks * (rows * bytes_a_row + 64)`, rounded up: 10,000 plain rows are
12.2 MB a tick (88 ticks per GiB, 1.5 s at 60 Hz), 2,000 rows 2.4 MB (440
ticks). A longer history than that needs fewer rows (record the squads you
are debugging), fewer ticks (record every Nth one; the file re-decides
each recorded call on its own), or a ring written out and started again
(`ekt_replay_write`, then a new log). When the file is written (`ekt_replay_write`,
which streams it frame by frame), each call is stored as what changed
since the previous one, with a key frame every 32 calls (replay format
13, `spec/replay-v13.md`). Measured (`cargo run --release -p ekit-core
--example replay_size -- record`, appendix A of the spec): a synthetic RTS
battle of 10,000 units (60 % of squads idle, 25 % moving, 15 % fighting)
is **about 24 bytes a row** per tick in the file (format 12: 1,216), and
writing 88 such ticks takes about a third of a second instead of 1.5 to 2
seconds; the golden test battles, whose inputs are random, take 45 to
150. A row whose every slot changes every tick cannot shrink: the worst
case stays the format-12 size, and takes as long to write. Old tools that
read only formats 1 to 12 take `expand_replay` (or `cargo run -p ekit-core
--example replay_convert -- expand IN OUT`).

**When to record.** Recording copies every row of a call (1,156 bytes of
candidates plus its inputs) into the log's ring; hashing reads the
decisions only. Because the same inputs give the same bits, a recording
does not have to be made the first time:

- **Hash always, record on demand.** Every tick, hash the decisions and
  the life table (`ekt_decisions_hash`, `ekt_life_hash`) and keep what the
  game needs to re-run a stretch of the match (its saves and inputs, as
  for a lockstep or replay system). After a mismatch, or with a bug
  report, re-run that stretch with recording on: the re-run decides the
  same bits, so its recording is the recording of the bug, and
  `ekt_replay_check_file` re-decides it anywhere.
- **Record the next N ticks.** Create the log once, off the tick. When
  asked (a console command, a test), set a counter to N; while it is above
  0, copy `out_decisions` before each `ekt_think`, call
  `ekt_replay_record_think(log, &a, before, ...)` after it, and count down.
  At 0, `ekt_replay_write` the log off the tick. The ring keeps the newest
  calls if N outgrows it.
- **Only these NPCs.** Leave the game's call unrecorded and, the same tick,
  give the NPCs to watch to a spare thinker (created once, `max_batch` the
  size of the subset): gather their rows, candidates and last decisions
  into small arrays in `npc_id` order, call `ekt_think` on the spare
  thinker with the same tick, and record that call. Rows are decided
  independently, so the subset gets the bits the full batch gave them
  (compare to be sure). Not with a life table: the spare call would run
  the residents' goal clock a second time; record the whole life call
  instead.

- **Replay log: the bug-report path.** `ekt_replay_create(brain, adapter,
  capacity_bytes, max_rows, &log)` makes a fixed ring; after each
  `ekt_think` call, `ekt_replay_record_think(log, &args, before, modes,
  life_before)` (section 3, "Replays") copies the call's inputs and outputs
  into it (the experimental `ekt_replay_record(log, state_version, raw,
  stride, candidates, rows, before, after, &report)` does the same for the
  deprecated `ekt_thinker_think_cpu`; no allocation; the oldest calls go when it is full;
  `ekt_replay_state` reports records and drops). Off the pulse,
  `ekt_replay_write(log, path)` saves one self-contained `.ekreplay` file:
  the brain, the adapter and the calls. Files named `.uaereplay` (the
  extension before the rename to Ekit, used by the oldest golden battles)
  are the same format and open the same way. `ekt_replay_check_file(path,
  &report)` re-decides every call anywhere on the deterministic CPU thinker
  and compares bit for bit; a mismatch names the record and the row
  (`first_mismatch_record`, `first_mismatch_row`). Rust:
  `ReplayFile::replay`. A reporter sends the file, a developer replays it
  without the game; a changed weight shows up as the first differing row.
  The log is bound to one brain and adapter pair: after a hot-swap, write it
  and create a new one (`crates/ekit-core/tests/replay.rs`).

  **File magics are frozen.** Every replay file starts with the 8 bytes
  `UAEREPL1` (`REPLAY_MAGIC`), whatever the format version that follows;
  binary brains start with `UAEBRN01` (`BRAIN_MAGIC`), training logs with
  `UAETRN01` (`TRAIN_MAGIC`) and the helper protocol's handshake with
  `UAEHOST1` (`ekit-remote`'s `MAGIC`). The `UAE` is the project's name before
  the rename to Ekit; the constants keep it on purpose, so every file ever
  recorded still opens and old and new tools read each other's files. A
  format change bumps the version word after the magic, never the magic.
  Inside a replay, each record starts with a `u32` marker, `RECD`
  (decisions), `RECM` (decisions with modes) or `RECP` (perception) read as
  big-endian ASCII (`0x52454344`, `0x5245434d`, `0x52454350`); those are
  frozen too. The separate,
  commercial Fatelock Workbench builds on these files: a decision viewer and
  designers' rules (`.checks`) run as pass/fail decision tests in CI.
- **Replays of life (format 8; 11 with the planner).** A call on the life path records too, so a
  companion, a schedule or a Nemesis-style NPC re-decides from a bug report
  like any other. Right before `ekt_thinker_think_life`, copy the call's
  residents with `ekt_life_save_rows(life, residents, rows, words, len)`
  (`EKT_LIFE_ROW_WORDS` opaque words each: goal, plan, plan step, progress,
  pulses on goal, deadline, the goal an interrupt saved, the event ring,
  the planner's facts and plan state);
  after it, `ekt_replay_record_life(log, ..., modes_or_NULL, pulse,
  residents, words, life)` stores the call, its pulse, each row's resident
  and every resident's state before and after the call. Between calls, push
  events with `ekt_life_push_event_recorded(life, log, resident, event)` and
  forget residents with `ekt_life_clear_recorded(life, log, resident)`;
  report planner facts with `ekt_life_set_facts_recorded(life, log,
  resident, facts)`, and give the log the thinker's planner node budget
  (`ekt_replay_set_planner_budget(log, nodes)`, the same number as
  `ekt_thinker_set_planner_budget`) so the replay defers the same rows.
  `ekt_replay_check_file` re-decides each life call from the state it
  carries and checks the decisions, the modes and every resident's state
  after the call bit for bit; `EktReplayReport` says what differed first
  (`first_mismatch_kind`: decision, report, mode, perception or resident)
  and how many life records the file holds. The replay also runs life
  forward from call to call through the recorded events and counts the
  calls whose residents started from a state that does not follow
  (`unrecorded_life_records`, `first_unrecorded_life_record`): an event the
  game pushed without recording it, or calls missing in between (a live
  buffer with gaps). That is a warning, not a mismatch. The replay digest
  (`ekt_replay_digest_file`, `replay_file_with_digest`) takes each life
  call's residents after the call through the lockstep life hash
  (`ekt_life_hash`, EKIT-AIHASH v1), so the desync tools see a goal, plan
  step or memory that diverged; files without life digest as before.
  *Why each record carries its residents' state* (and not one snapshot of
  the whole table at the start): a crash dump keeps only the last seconds,
  a ring drops its oldest calls, and a live stream drops frames when the
  viewer is slow; with the state in each record, any window of records
  re-decides on its own, with no keyframe to find and no table-sized
  snapshot. It is how format 7 already stores each perceived row's memory.
  A row costs `1 + 2 * 45` words more (364 bytes, next to its 1,156-byte
  candidates). Since replay format 11 (the planner) each resident's state
  is 45 words and a life record carries the planner node budget; a log
  with life records is written as format 11, and format 8 to 10 life
  records (34 words, no planner state) still load and re-decide. Logs
  without life are still written as format 10, 9, 7 or 6; formats 1 to 7
  load and re-decide exactly as before.
  *Trimming.* `ekt_replay_write_last(log, keep_calls, path)` writes only the
  last `keep_calls` calls (a crash dump's last seconds), and
  `ekt_replay_trim_file(path, keep_calls, out)` trims a saved file of any
  format; the calls left out count as dropped before the file was written.
  The golden life battle (`tests/golden/battle-life.ekreplay`) re-decides
  to one digest on every CI platform (`crates/ekit-core/tests/replay_life.rs`).
- **Training log (offline).** Learning stays off the pulse.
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
  replays a held-out batch and keeps the old brain on failure.
  Deterministic: the same log and settings give the same file. In
  `crates/ekit-core/tests/train.rs` NPCs explore three verbs in a world with
  a hidden reward rule, and the trained brain recovers the rule
  (`charge = hp - threat`, `hide = threat - 0.5`) and earns more on held-out
  situations. This is how NPCs that play against each other can improve:
  log the fights, train offline, hot-swap the result.

### Reading a recording back (experimental)

This section is the specification of the `ekt_replay_reader_*` calls
(`ekt_experimental.h`, not covered by the ABI freeze; requested by the
`warband` game, which carried its own reader of the file bytes). They hand
back the calls a recording holds, one at a time, so a game can play a fight
again from its recording without parsing the format. No format changed: the
reader reads every replay format the checker reads (1 to 14) and upgrades
old files itself, as `ekt_replay_check_file` does.

```c
EktReplayReader *rd = NULL;
if (ekt_replay_reader_open_file("fight.ekreplay", &rd) != EKT_STATUS_OK) { /* refused */ }
for (;;) {
    EktReplayCall call;
    uint32_t has = 0;
    memset(&call, 0, sizeof call);
    call.struct_size = sizeof call;
    if (ekt_replay_reader_next(rd, &has, &call) != EKT_STATUS_OK || !has) break;
    /* call.rows rows: call.inputs (call.input_len floats), call.npcs,
       call.before, call.after, call.candidate_runs / candidate_list /
       chosen when the call scored candidates, call.report */
}
ekt_replay_reader_destroy(rd);
```

- **Open.** `ekt_replay_reader_open_file(path, &rd)` or
  `ekt_replay_reader_open_memory(bytes, len, &rd)` (the reader keeps no
  pointer to `bytes`). Both read and decode the whole file at once: off the
  pulse, like `ekt_replay_check_file`; they allocate the file and its
  decoded calls (about the size of the file expanded to format 12). A file
  that cannot be read, is truncated, corrupt or not a replay returns
  `EKT_STATUS_INVALID_ARGUMENT` with a message and `rd` NULL, the status
  `ekt_replay_check_file` returns for the same file; nothing panics across
  the ABI.
- **Step.** `ekt_replay_reader_next(rd, &has, &call)` fills a caller-owned
  `EktReplayCall` whose `struct_size` the caller set (a smaller size is
  refused with nothing written, `has` included; the library writes its own
  size back). `has` is
  1 for a call, oldest first, and 0 after the last (then `call` is all 0 and
  stays so). Perception records and life events between calls are not
  calls; the next call says they were there.
- **What a call holds.** `index`, `rows`, `row_stride`, `state_version`,
  `input_format` (`EKT_INPUT_*`; fixed-point rows are handed back as the
  engine converted them to `float`), `inputs` (`input_len` floats), `npcs`
  (one `EktNpcCandidates` a row), `before` and `after` (one `EktDecision` a
  row), `candidate_runs` (one a row) and `candidate_list`
  (`candidate_count`) when the call scored candidates, `chosen` (each row's
  index in its run, `EKT_NO_ID` for none) when it was recorded, and the
  `report` as recorded (`measured_cpu_ns` 0 in recordings after
  1.0.0-rc.1; `used_threads`, `think_options`, `rows_nonfinite` 0). The
  arrays belong to the reader and stay valid until the next call on it
  (`next` or `destroy`). That is the only promise: today they last until
  `destroy`, but a later reader may stream the file, so copy what you keep.
  An empty array is NULL. `EktReplayCall` has the platform's C layout; the
  header checks it on 64-bit targets, and with 32-bit pointers (WebAssembly,
  32-bit ARM) the pointer fields sit at other offsets, with no pads added.
- **Threads and memory.** A reader is a handle like any other: use it from
  one thread at a time (two readers may run on two threads). Its memory,
  the file and its decoded calls, comes from the allocator given to
  `ekt_set_allocator` when there is one.
- **Flags and what is left out.** `flags` holds `EKT_REPLAY_RECORD_*`
  bits: `THINK` (recorded by `ekt_replay_record_think` with an option; a
  call without one is a plain record), `CANDIDATES`, `CHOSEN`, `CHECKED`,
  and the parts this first version does not hand back: `OUTCOMES`,
  `MODES`, `LIFE` (life call or life events), `SQUAD`, `ROUTINE`,
  `PERCEPTION`, and `FIXED_POINT` (the call was given Q16.16 or Q48.16
  rows: `inputs` holds them converted to `float`, the integers are not
  handed back). Those are also in `left_out`, so nothing is dropped
  silently: a call with `left_out` 0 is handed back whole. Its rows and
  decisions are handed back either way.
- **Tests.** `crates/ekit-ffi/tests/replay_reader.rs` reads every
  conformance replay (`conformance/vectors/replay`, formats 1 to 14) and
  golden battle back: each opens exactly when the core decodes it, and
  each that re-decides bit for bit without life state reads back to the
  digest `ekt_replay_digest_file` gives. It also cuts a recording at every
  byte (each cut refused) and flips bytes through it (refused or read,
  never a panic). `examples/c/replay_check.c` reads every file it checks
  back through these calls.

## 8. Hot-swap

`ekt_slots_create(brain, adapter, replay_raw, row_stride, replay,
replay_rows, &slots)` copies the live brain + adapter into two slots, with a few
held-out replay rows. `ekt_slots_stage_files` / `ekt_slots_stage_text` (off
the tick and the pulse) parse the new pair, check it against the live one
(same `schema_version`, feature count, action and goal names, target
features, layer shapes and adapter fields) and replay the held-out rows;
anything else is refused with a plain error and the live pair stays.
`ekt_slots_flip` at the pulse boundary makes the staged pair live (no
allocation); `ekt_slots_live` returns the handles to think with and the
generation. Decisions, legal lists and `EktLife` goals, plans and memory
survive a swap (`crates/ekit-core/tests/swap.rs`). A hot-swap keeps the
style names, and may add or drop curves. A thinker's rows are as wide as
the inputs of the brain it was created with (its features plus one column
per curve), so the first think call with a swapped brain that has more
curve columns grows the thinker's row buffers: one allocation per buffer,
that call only (`EKT_STATUS_CAPACITY_EXCEEDED` if memory is short; nothing
is decided). Every later call allocates nothing. To keep even that call
off the tick, create the thinker with the widest brain it will be given,
or create a new thinker after the swap. CPU only; through the helper as
`ekt_remote_slots_*`.

## 9. Stability: C ABI 1

**Layout checks.** Compiled as C11 or C++11 (or later), both headers check
every struct's size and field offsets against the library with
`_Static_assert` / `static_assert`, so a header and library that drifted
apart fail to compile. Structs with pointer or `size_t` fields
(`EktTensorView`, `EktTensorViewMut`, `EktRemoteOptions`) and alignments
are checked on 64-bit targets only; on 32-bit targets every other struct
has the same size and offsets (i686 Linux aligns `uint64_t` to 4).

**Start with the 1.0 core.** `include/ekt_core.h` declares the 39
functions (and only the types they use) covered by the ABI freeze, with
one more slot reserved: load a brain and an adapter (from a file or from
memory), decide a batch or a range of it (with or without a life table;
why each row decided what it did comes back through `out_why`), tell
residents about events, hash decisions and life, snapshot and restore,
record, read and check a replay, record a sync trace. Most games never need more. The list,
the reasons and what was left out are in [api-1.0.md](api-1.0.md); CI keeps
`ekt_core.h` equal to `docs/api-1.0-core.txt` and at most 40 functions.

**Experimental: not covered by the ABI freeze.** Everything else is in
`include/ekt_experimental.h` (which includes `ekt_core.h`): the GPU engine
and GPU thinker, the helper process, training logs, census, shares, squads,
schedules, needs and orders, crowd budgets, hot-swap slots, perception
memory, console hooks and the remaining helpers. They work and are tested,
but may change or be removed in a later release (announced in the
changelog). `ekt.h` stays the full header, so existing code compiles
unchanged; the three headers mix in any order, and their declarations are
generated byte for byte from `ekt.h` (a test fails on any drift).
`examples/c/core_smoke.c` builds against `ekt_core.h` alone.

**ABI layout is pinned.** `crates/ekit-ffi/tests/abi_layout.txt` records
the size, alignment and field offsets of every `#[repr(C)]` type; CI fails
with a diff if one changes (regenerate an intended change with
`EKT_WRITE_ABI_LAYOUT=1 cargo test -p ekit-ffi --test abi_layout`).

`EKT_ABI_VERSION` is **1**: the interface is frozen. No struct in `ekt.h`
changes size and no function changes signature while it is 1. New
functions, and new meanings for reserved words (0 = the old behaviour), keep
it at 1; only a breaking change would make it 2.

- **Room to grow.** Every struct a game fills ends in reserved words that
  must be 0 (`EktNpcCandidates.reserved2[1]`, `reserved_tail[4]` on
  `EktRingConfig`, `EktEngineOptions`, `EktSliceOptions`,
  `EktRemoteOptions`); every report the library fills ends in reserved
  words it writes as 0 (`reserved_tail[8]` on most reports,
  `reserved_tail2[1]` on `EktTraceEntry`; modes took the rest, see
  [modes](designer-guide.md#9-modes-alert-levels-and-other-states)). A
  reserved field that gives up words is renamed (`reserved` becomes
  `reserved2`, `reserved_tail` becomes `reserved_tail2`, and so on) while
  its end offset and the struct size stay put, so code that touched the
  old words stops compiling instead of reading a moved field. A
  later version gives a reserved word a meaning, with 0 meaning the old
  behaviour. A non-zero input word is
  refused (`EKT_STATUS_INVALID_ARGUMENT` for options; for a candidate row,
  the row fails and keeps its last decision; for a ticket,
  `EKT_STATUS_INVALID_TICKET`), so a game built against a later header is
  never silently misread.
- **One way to do each thing.** `ekt_engine_create(config, options,
  &engine)`, `ekt_plan_create(engine, graph, slice_or_NULL, cap_ns, &plan)`
  with the same rule as `ekt_remote_plan_create`,
  `ekt_thinker_create(brain, max_batch, max_trace, threads, &thinker)`, and
  `ekt_remote_brain_load_file(..., threads, gpu_rows, &brain)`. Brains,
  plans and life tables in the helper are freed with `ekt_remote_*_destroy`.
  `ekt_engine_options_default` exists for the engine options.
- **Everything that can fail returns a status.** `ekt_thinker_threads`,
  `ekt_thinker_gpu_cutoff_rows` and `ekt_squads_leader_of` answer through an
  out-parameter (a NULL handle or an out-of-range NPC is an error, not a
  look-alike value); `ekt_remote_slots_destroy` returns the host's unload
  error. Boolean outputs are `uint32_t`.

Format versions in brief: brain format 19 (older binary brains still load),
replay format 13 (compact frames, written for every non-empty log without
format-14 squad/routine `RECT` options) and 14 (`spec/replay-v14.md`, when a
`RECT` record carries `THINK_SQUAD` or `THINK_ROUTINE`; an empty log is the
format-6 file; `expand_replay` gives the format the older writer chose for
formats <= 13: 12 with `ekt_think` records with options, 11 with life
records or events, 10 with routine records, 9 with squad records, 7 with
perception records, otherwise 6; older files, format 8 life records among
them, are widened on read), training format 2,
helper protocol 10, decision-math version 3.

## 10. C examples

All in `crates/ekit-ffi/examples/c/`, built and run in CI on Linux (GCC),
macOS (Clang) and Windows (MSVC `/W4 /WX`):

| file | shows |
|---|---|
| `console_smoke.c` | the console hooks: the game's allocator, log sink and clock, files read by the game and handed over as buffers, zero allocations per frame after warm-up, a replay written and re-decided in memory |
| `core_smoke.c`, `core_life.c`, `core_modes.c`, `core_fixed_point.c`, `core_memory_load.c`, `core_rollback.c` | the 1.0 core with `ekt_core.h` alone: one call with its why snapshot and replay; life events and a recorded life replay; modes carried by the game; fixed-point rows; brain and adapter from memory; rollback with the AI state in the game's frames |
| `frame_budget.c` | bounding a frame with `ekt_core.h` alone: a cursor over `ekt_think_range`, 1,500 of 10,000 NPCs per frame, each slice the whole batch's bits |
| `think_cpu.c` | text brain + adapter on the CPU thinker, no GPU: lint, names, traces, compact rows, explain, stale apply, life, hot-swap, replay, styles, threads, budgets, priority, shares, squads |
| `smoke.c` | sync GPU engine, plus the row ops |
| `async_smoke.c` | async GPU tickets |
| `tick_loop.c` | budgeted GPU job driven by `ekt_engine_tick`, warmup, measured cutoff |
| `remote_loop.c` | the out-of-process helper with kill + respawn |
| `replay_check.c` | re-decides replay files through the C ABI, bit for bit (the golden battles in CI, on Linux ARM64, WebAssembly, Android and iOS too) |
| `desync_check.c` | the desync-check kit: re-decides the golden battles with and without flush-to-zero and prints a PASS/FAIL report ([desync-check.md](desync-check.md)) |

Each file's header comment has its build line. `smoke.c`,
`async_smoke.c`, `tick_loop.c` and `remote_loop.c` use experimental paths.

## Experimental: GPU and helper process

> **Experimental.** Everything below works and is tested, but its behaviour
> may still change between releases, and none of it is covered by the
> determinism promise (see [determinism.md](determinism.md)). The CPU
> thinker is the default and the CPU-only library contains none of it (the
> entry points answer `EKT_STATUS_UNSUPPORTED`). The GPU wins only above roughly 4,000
> rows per frame on real GPUs and never on software adapters (see
> `MEASUREMENTS.md`).

### GPU thinker

- **The GPU profile returns the same three ids.**
  `ekt_gpu_thinker_create(engine, brain, rows, &gt)` prepares the brain's
  layers as a GPU plan (load time), and `ekt_thinker_think_gpu(thinker,
  brain, engine, gt, ...)` takes `ekt_thinker_think_cpu`'s arguments: the
  layers run on the GPU (one pass per style present in the batch, rows
  gathered by style), and everything that decides runs on the CPU with the
  CPU thinker's own code (the adapter, the masks, the switch cost, the
  target terms, the softmax, the supervisor, the verb/target/waypoint pick,
  the trace), fed the GPU's logits (`CpuThinker::think_batch_with_logits`).
  So verb, target and waypoint are the CPU thinker's for every row whose two
  best verbs are not within the GPU's floating-point noise (the engine's
  known limit: GPU sums are not bit-identical); `used_gpu = 1` in the
  report. `crates/ekit-core/tests/gpu.rs` runs 5120 rows (two roles, styles,
  interrupts, failed and no-legal rows): 0 rows differ. Life goals stay on
  the CPU path. Its own code allocates nothing per call; what remains is
  wgpu's per-submission bookkeeping, exactly what a plain run of the plan
  costs (`tests/tick_alloc.rs`: two passes, twice a plain run, nothing
  more). Hot-swap works on it unchanged: the GPU thinker uploads the live
  brain's weights every call, so a flipped pair is live on the next call
  (`tests/gpu.rs::gpu_thinker_follows_a_hot_swap`). A `GpuThinker` is built
  for one input width and refuses a brain with another (`ShapeMismatch`), so
  create a new one after a swap that adds or drops curves.
- **Measured GPU cutoff.** A fresh thinker's cutoff is "never":
  `ekt_thinker_gpu_cutoff_rows` reports `UINT32_MAX`, and no batch should go
  to the GPU until a measurement says so. At load, after `ekt_engine_warmup`,
  `ekt_engine_measure_cutoff(engine, brain, thinker, max_rows, runs,
  &report)` times batches of 64, 128, ... rows on both paths on this machine
  (CPU `think_cpu` against `ekt_thinker_think_gpu`; median of `runs`) and
  sets the thinker's cutoff to the smallest size from which the GPU stays
  ahead. The game then routes a batch of `n` rows to the GPU only when
  `n >=` the cutoff `ekt_thinker_gpu_cutoff_rows` reports. On a software
  adapter (lavapipe, WARP) the GPU never wins and the cutoff stays "never";
  that is the right answer there. `ekt_thinker_set_gpu_cutoff_rows` restores
  a saved value. `tick_loop.c` prints the measurement.
- **The graph path.** A text brain compiles to one linear layer, so the same
  file builds the GPU graph (`ekt_brain_build_graph`). The graph path takes
  only features and a dense mask: it does not apply `target_features`,
  `target` weights, `switch_cost`, `keep_bonus`, `consider` lines, timing,
  target or `remember` lines, so for those use the CPU thinker (or the GPU
  thinker above, which decides on the CPU). Styles:
  `ekt_brain_bind_inputs_styled(brain, style, ...)` binds a style's slice to
  the same graph: group rows by style and run one pass per group
  (`crates/ekit-core/tests/styles.rs`, `tests/gpu.rs`).
- **Arena math.** The GPU ring is sized at create and never grows. For the
  brain graph of `B` rows the largest live tensor is the widest activation,
  `B * max(hidden, action_count) * 4` bytes (the first layer's input is
  `B * feature_count * 4`); every value of the graph lives in the slot's
  arena at once, so the arena must hold the features, the mask, every
  layer's output and the softmax scratch for `B` rows, plus the weights.
  `ekt_brain_max_batch(brain, &ring)` does this arithmetic for a ring and is
  the `max_batch` the GPU path accepts; `ekt_engine_measure_cutoff` reports
  it as `gpu_max_batch`. Everyone beyond it keeps their last action that
  frame.

### GPU tensor engine

The engine under the GPU thinker: a static dataflow graph (add, mul,
matmul, ReLU, softmax, reductions) run from a fixed ring buffer that never
allocates after init, with async tickets, a per-frame GPU budget
(`ekt_engine_tick`), a per-dispatch time cap that stays under the Windows
GPU timeout, warmup at load (`ekt_engine_warmup`) and opt-in GPU timing. Its
full reference, including every buffer, kernel and limit, is
[gpu-engine.md](gpu-engine.md).

### Optional helper process (`ekit-remote`)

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
  `ekt-host` with `std::process::Command` (path: the option, else next to the executable;
  `$EKT_HOST_PATH` is honoured only in debug builds or with the `host-path-env` feature, so a
  shipped game's environment cannot choose the executable it starts) and waits (bounded) for its engine. `prepare`, `destroy_plan` and `respawn` are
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
- *The whole pulse through the host.* Not only the GPU engine: the CPU
  thinker runs in `ekt-host` too, and with it everything a strategy game's daily pulse needs, so
  a mod whose engine forbids libraries from spawning threads or doing heavy work in its tick can
  put the whole thing in the helper.
  - *Threads.* `RemoteBrainOptions::threads` / `threads` of `ekt_remote_brain_load_file` give the
    host's thinker worker threads (through C: `EKT_THREADS_PER_CORE` = one per core of the host
    machine, `0` and `1` = none; in Rust `0` = one per core); the game process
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
  - *The GPU thinker in the host.* `RemoteBrainOptions::gpu_rows` /
    `gpu_rows` of `ekt_remote_brain_load_file` prepare a `GpuThinker` for the slot in the host, and
    `think_gpu` / `ekt_remote_think_gpu` run the brain's layers on the helper's GPU with the
    CPU thinker's decision on the logits: the same three ids, `used_gpu = 1`. The helper owns
    the GPU, so a game whose engine forbids a library from touching the GPU still gets it.
    Refused with `Busy` while a GPU job is in flight, like `think`; not with life (goals stay
    on the CPU path).
  - *No GPU needed.* `RemoteOptions::gpu` / `EktRemoteOptions.gpu_mode`:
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
- *Brains in the host.* `ekt_remote_brain_load_file` loads the same files
  into `ekt-host`; `ekt_remote_think_cpu` runs the same thinker there and
  returns the same ids bit for bit (`crates/ekit-remote/tests/remote.rs`).
  Brains are re-loaded on `ekt_remote_respawn`; a think is refused with
  `BUSY` while a GPU job is in flight.
