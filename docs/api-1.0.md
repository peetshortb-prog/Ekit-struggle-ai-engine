# The 1.0 C API: a small frozen core, everything else experimental

Fatelock promises that its C ABI does not break. That
promise is only worth something if it covers a surface small enough to keep
forever. `ekt.h` has 256 functions; nobody can promise all of them. So 1.0
splits the API in two:

| Header | What | Promise |
|---|---|---|
| `include/ekt_core.h` | **The 1.0 core**: 39 functions (cap: 40) | Covered by the ABI freeze. Signatures, struct layouts and behaviour stay while `EKT_ABI_VERSION` is 1. |
| `include/ekt_experimental.h` | Everything else (217 functions) | **Not covered by the ABI freeze.** Works and is tested, but may change or be removed in a later release (always announced in `CHANGELOG.md`). |
| `include/ekt.h` | Both, in one self-contained file | Unchanged: existing code keeps compiling. |

`ekt_core.h` plus `ekt_experimental.h` declare exactly what `ekt.h` declares,
byte for byte (generated from it; `crates/ekit-ffi/tests/core_header.rs`
checks). The three headers mix in any order. A new integration should start
from `#include "ekt_core.h"` and add `#include "ekt_experimental.h"` only in
the files that need an experimental call, so the dependency is visible.

`ekt.h` stays one self-contained file rather than including the other two,
because it is what cbindgen generates (CI regenerates and diffs it) and what
engine plugins copy on their own (the Unreal plugin's workflow copies
`ekt.h` alone). Its conventions comment says which part is experimental.

The file names stay `ekt_*` for now; the Fatelock rename (to
`fatelock_core.h` and so on) is a separate, later step.

## The core list

The list is `docs/api-1.0-core.txt` (one name per line). CI checks it two
ways: `scripts/check-core-api.py` (lint job) fails if `ekt_core.h` declares a
function the list does not name, or the list names one the header does not
declare, or the list plus its reserved slots exceed 40; and the `header` job
regenerates both split headers from `ekt.h` and the list.

| Group | Functions | Why it is core |
|---|---|---|
| Version and errors (3) | `ekt_abi_version`, `ekt_status_str`, `ekt_last_error_message` | Every integration checks the ABI at startup and reports errors. |
| Brain (6) | `ekt_brain_load`, `ekt_brain_load_file`, `ekt_brain_destroy`, `ekt_brain_verb_id`, `ekt_brain_name_count`, `ekt_brain_name` | Load a brain from a file or from memory and unload it; map names to ids and back. |
| Adapter (3) | `ekt_adapter_load_file`, `ekt_adapter_load_text`, `ekt_adapter_destroy` | The game's numbers become the brain's features. A game whose files live in its own archive loads both from memory. |
| Thinker (4) | `ekt_thinker_create`, `ekt_thinker_destroy`, `ekt_think`, `ekt_think_range` | The decision itself: one think call taking an args struct (`EktThinkArgs`, see below), and its range form so a game's job system can split a batch. |
| Life (5) | `ekt_life_create`, `ekt_life_destroy`, `ekt_life_push_event`, `ekt_life_clear`, `ekt_life_save_rows` | Goals, plans and `remember` lines are part of the brain language; `ekt_think` reads the table when given one. The game tells a resident what happened, resets one that died, and copies rows out for a recorded call. |
| Hashes (2) | `ekt_decisions_hash`, `ekt_life_hash` | The lockstep checksum: peers compare one number per tick (EKIT-AIHASH v1). |
| Rollback (2) | `ekt_snapshot` (with `buf` NULL it reports the size), `ekt_restore` | A rollback game rewinds the AI with its own state: the thinker's last tick and the life table into a caller-owned buffer (`spec/snapshot-v1.md`), restored before a re-simulation that must decide the same bits. A core program passes NULL for `memory`. |
| Replay (6) | `ekt_replay_create`, `ekt_replay_destroy`, `ekt_replay_record_think`, `ekt_replay_write`, `ekt_replay_digest_file`, `ekt_replay_check_file` | Record an `ekt_think` call with every option from its own args, write, read and re-check a replay: the proof that decisions are bit-identical everywhere. |
| Sync tracer (8) | `ekt_sync_open`, `ekt_sync_close`, `ekt_sync_begin_tick`, `ekt_sync_end_tick`, `ekt_sync_record`, `ekt_sync_record_decisions`, `ekt_sync_write`, `ekt_sync_write_file` | Most desyncs are in the game's own simulation, not the AI. Recording per-tick state next to the decisions is what finds them. |

39 functions and one reserved slot: 40 of 40. The reserved slot is
`ekt_sync_describe_channel` (a sync channel's field schema; it comes with
`.ekitsync` version 2, after the Workbench reads `.ekitsync` with a sidecar
schema). Every slot is assigned: a function joins the core only by trading
with one that leaves, and after the freeze nothing leaves.

Why a row decided what it did is not a function: it is the `out_why`
option of the think call (`EktWhy`, below), written by the call that made
the decision, with every option that call used.

The core also holds the types and constants these functions use (and only
those): `EktStatus`, `EktTraceReason`, `EktRowStatus`, the handles
`EktBrain`, `EktAdapter`, `EktThinker`, `EktLife`, `EktMemory`, `EktReplay`,
`EktSyncLog`, the structs `EktTensorView`, `EktNpcCandidates`,
`EktDecision`, `EktTraceEntry`, `EktThinkReport`, `EktModeState`,
`EktReplayReport`, `EktTargetFeaturesExtra`, `EktThinkArgs`, `EktCandidate`, `EktCandidateRun`,
`EktWhy`, `EktWhyVerb`, `EktWhyTerm`, `EktWhyVeto`, `EktSourceSpan`, and
the `EKT_MAX_*` constants, `EKT_NAME_FEATURE` to `EKT_NAME_MODE`,
`EKT_LIFE_ROW_WORDS`, `EKT_THREADS_PER_CORE`, the `EKT_REPLAY_MISMATCH_*`,
`EKT_INPUT_*`,
`EKT_OUTCOME_*`, `EKT_THINK_*`, `EKT_WHY_*` and sync flag constants. Two
tests check the core is closed: `ekt_core.h` compiles alone, and every
`ekt_*` function its comments name is a core function or is marked
`(experimental)` where it is named.

`EktRowStatus` codes 0 to 8 are frozen. Codes 8 to 15 are decided rows
carrying a note; codes 16 and above are failed rows (the row kept its last
decision). A later library may add codes in either band, so a program
reads a code it does not know by its band: `status >= 16` (or 1 to 5) is
a failed row, whatever the library version. Code 8,
`EKT_ROW_STATUS_NONFINITE`, marks a row that was decided although a legal
verb's logit or score was not finite (finite inputs whose weighted sum
overflows to +inf or -inf, such as values near +-3e38): it got the supervisor's fallback
with score 0, or, when only some legal verbs overflowed (a sum at -inf),
the best of the others. It is not counted in `rows_failed`,
`EKT_THINK_STRICT` does not refuse it, and it changes no decision (the
thinker already counted such rows; it now also says which). The report
counts them: `EktThinkReport.rows_nonfinite` (a former reserved word; 0
from an older library). A game that wants to know "did this frame blow
up?" tests `rows_failed + rows_nonfinite == batch_rows`: then no row was
decided normally; `rows_failed == batch_rows` alone misses a frame whose
every row overflowed.

### Experimental for 1.0, although the brain language has them

Three parts of the engine work and are tested, but their C calls are not
in the core, so the freeze does not cover them yet:

- **The planner**: `plan auto` goals, `ekt_life_set_facts`, the planner
  budgets and reports (`ekt_thinker_set_planner_budget`,
  `ekt_thinker_planner_report`, `ekt_life_plan_info`,
  `ekt_life_explain_plan`, `ekt_replay_set_planner_budget`) and
  `EKT_NAME_FACT`. A brain with `plan auto`
  loads and decides through the core calls; what is experimental is
  telling the planner facts and reading its state. `ekt_life_set_facts`
  joins the core when the planner is ready (that needs a slot trade: all
  40 are assigned).
- **The perception memory table**: every `ekt_memory_*` and
  `ekt_perceive_*` call, `ekt_memory_hash` included. The `EktMemory` handle
  type is in the core only because `ekt_snapshot` and `ekt_restore` take
  one: a core program passes NULL for `memory`.
- **The `_recorded` life calls** (`ekt_life_push_event_recorded`,
  `ekt_life_clear_recorded`), which write a life event into a replay as it
  happens. A core program records think calls with
  `ekt_replay_record_think`, whose `life_before` carries each resident's
  state, so the replay re-decides every call without them (it reports such
  records as `unrecorded_life_records`, which is not a mismatch).

### `ekt_think`: one call, an args struct that can grow

```c
EktThinkArgs a = EKT_THINK_ARGS_INIT;  /* every option off, struct_size set */
a.batch_rows = n;
a.brain = brain; a.adapter = adapter;
a.inputs = (EktTensorView){ fields, n * FIELDS }; a.row_stride = FIELDS;
a.npcs = rows; a.out_decisions = decisions; a.out_report = &report;
ekt_think(thinker, &a);
```

`EktThinkArgs` starts with `struct_size` and ends in reserved words, so
fields can be added without a new function. The rule, one way: a library
reads only the `struct_size` bytes the caller was built with. A smaller
size (an older header) is accepted when it ends where a field starts, at
or past `offsetof(EktThinkArgs, out_traces)`, and every field past it reads
as 0 (off); a larger size (a newer header) is accepted when every byte past
the library's own struct is 0. `why_size` works the same way for
`EktWhy`: any size of a published `EktWhy` version (today only version
1's), and the library writes that version. Everything a think call needs
is in it; each option left NULL or 0 is off and decides exactly as before,
bit for bit:

| Field(s) | Option |
|---|---|
| `life`, `residents`, `pulse` | The life table (goals, plans, `remember` lines): what `ekt_thinker_think_life` did. |
| `candidate_runs`, `candidate_list`, `candidate_count`, `out_candidate` | **Candidate scoring**: each row's verbs are scored against its own run of game-supplied candidates (points, cover spots, entities; up to `EKT_MAX_RUN_CANDIDATES` each, optionally for one verb), with the brain's `target` lines and curves, and `out_candidate` gets the winning index. The run replaces the row's 32 target slots (scored with the same terms, without the squad target hysteresis). Ties go to the first candidate in run order, so sort each run by a stable id. No brain-language change. |
| `outcomes` | **Action outcome feedback**: per row, `EKT_OUTCOME_RUNNING`, `_SUCCEEDED` or `_FAILED` for its current action. Succeeded or failed ends the verb (no `min_commit` hold, no switch cost, its `cooldown` starts); a failed verb is not legal for that one pulse unless it is the only legal one (it is legal again the next pulse: give it a `cooldown` to keep the NPC from retrying it every other pulse). |
| `input_format`, `fixed_inputs`, `fixed_input_len` | **Fixed-point rows**: Q16.16 `int32` or raw Q48.16 `int64` (Photon Quantum `FP.RawValue`), converted the same on every machine (round to nearest even, then `* 2^-16`): exact for `|x| <= 256`; above that the nearest float (24 significant bits), never clamped. |
| `out_why`, `why_size` | **Why snapshot**: per row a fixed-size, versioned `EktWhy`: the top 4 verbs with probability, logit and its parts (bias, target, switch, mode, the rest), each verb's largest terms, the vetoes that fired and why, mode, style, reason. Each verb carries the `rule_id` of its `action` line (no span); each term and veto carries the `rule_id` and the line and column of the brain line behind it (a style's line when the row's style set the weight; `ekt_brain_rule_span` gives the file). Rule ids are positional: valid only with the brain hash of the brain that produced them (brain-v1 section 18.2). |
| `out_row_status` | **Row status**: per row an `EktRowStatus` code (`uint32_t`): decided, failed and why (bad observation, reserved word set, too many legal verbs, a mode or style the brain lacks), decided with unknown verb ids ignored, decided although its scores were not finite (`EKT_ROW_STATUS_NONFINITE`), or no legal verb. A game reads it instead of guessing from `rows_failed` which NPC kept its last decision. |
| `out_modes` | **Modes**: per row the `EktModeState` after the call, for a brain with `modes = ...`. The game stores it with the NPC and sends `mode_id` and `mode_age_pulses` back in the NPC's next row. |

`out_row_status` and `out_modes` are written when the call returns
`EKT_STATUS_OK`; a call refused before it looked at the rows writes
neither. `ekt_think_range` writes only its range's entries, so workers
fill one shared array each. Neither changes a decision or sets a
`think_options` bit.

**Exact input length.** `inputs.len` (or `fixed_input_len` for
fixed-point rows) must be exactly `batch_rows * row_stride` values, or
`batch_rows * feature_count` without an adapter: any other length is
`EKT_STATUS_SHAPE_MISMATCH` and nothing is decided. A buffer of another
length means the game's row width and the brain's disagree, and deciding
the rows that happen to fit would hide it. `ekt_think_range` checks the
whole batch's length the same way. The deprecated think calls keep their
older rule (a row the buffer misses fails alone).

**Empty batch or range.** `ekt_think` with `batch_rows == 0` and
`ekt_think_range` with `row_count == 0` (including `first_row ==
batch_rows`, the tail worker of a split) return `EKT_STATUS_OK`. The report
is written zeroed with `state_version` echoed; no other output is written;
every array may be NULL; for an empty batch `inputs.len` (and
`fixed_input_len`) must be 0. The call is not a tick: no tick check, the
thinker's last tick unchanged, no life pulse, and `ekt_replay_record_think`
records nothing for it. A range that starts past the batch is still
"row range outside the batch" (`EKT_STATUS_INVALID_ARGUMENT`). With
`EKT_THINK_STRICT` an empty call is refused (`EKT_STATUS_SHAPE_MISMATCH`)
as before, so a development build still catches a count that was never
filled. The deprecated think calls keep refusing an empty batch.

**Bounding a tick.** The core takes no time or cost budget: `ekt_think`
decides every row it is given, and what a row costs depends on the brain's
shape (measured from about 0.3 to 19 microseconds per row). A game that
must bound a frame does it from its own side with a row budget it owns:
decide `ekt_think_range(thinker, &args, first, n)` slices of a batch,
`n` rows at a time, as many slices as the frame allows, and carry
`first` over to the next frame (an empty slice at the end of the batch
is fine, see above). Size `n` per brain from your own measurements on
the target machine (`frame_cost`, `MEASUREMENTS.md` section 1.5), with
room for load. The rows decided are then the game's decision, so the
same split replays the same; a deterministic cost cap in the core may
come later through a reserved word, with 0 meaning none.

**Layout.** `EktThinkArgs` is 256 bytes where pointers are 64 bits and 176
where they are 32 bits, and stays that size: a new field takes reserved
words. The two pointers above took the first two (offsets 200 and 208; 120
and 128 with 32-bit pointers), and five remain. A columnar input path (slimmer
rows than the 1,156-byte `EktNpcCandidates`, as parallel arrays) is
planned through one of them, with 0 meaning today's rows. With 32-bit pointers
(`EKT_POINTER_32`, which the header defines from `UINTPTR_MAX`) each of
them is followed by a `uint32_t` pad that must be 0, so a pointer takes
the eight bytes of the word it replaced on every target. The header
asserts both layouts (C11, C++11).

**Determinism checks.** `EktThinkArgs::flags` 0 (the zeroed default)
turns on two checks, made before anything is decided: the rows' `npc_id`s
must be strictly increasing (`EKT_STATUS_NPC_ORDER`: an NPC listed twice
or out of order would make its decision depend on the batch order), and
the call's tick (`pulse` with a life table, else `state_version`) must be
greater than the last checked call's on this thinker
(`EKT_STATUS_TICK_NOT_ADVANCING`; `ekt_think_range` accepts the same tick
for the ranges of one batch). `ekt_restore` puts the thinker's last tick
back. `EKT_THINK_UNCHECKED` turns the checks off. A caller built against
a header from before `flags` (a smaller `struct_size`) reads it as 0, so
it gets the checks too; the deprecated think
calls never check. `ekt_think` reads no clock (its report's
`measured_cpu_ns` is 0).

**Going back in time on purpose.** The tick check refuses a game that
loads a save or starts a new match with the same thinker: its ticks start
again below the last one. Two ways to say it is deliberate, neither of
which gives up the `npc_id` order check as `EKT_THINK_UNCHECKED` would:

- `EKT_THINK_RESET_TICK` (flag bit 2) on the **first call** after the load
  or the new match: that call's tick is accepted whatever the last tick
  was, and becomes the last tick. Each thinker needs it once, so with
  `ekt_think_range` each worker's thinker gets it on its first call. Never
  set it on every call: that is the tick check turned off. It has no
  effect with `EKT_THINK_UNCHECKED`, changes no decision and is not
  recorded in a replay.
- A snapshot from before any tick: `ekt_snapshot(thinker, NULL, NULL, buf,
  len, NULL)` right after `ekt_thinker_create` holds "no tick yet", and
  `ekt_restore` of it puts that back. A rollback game needs neither: it
  restores the snapshot of the frame it goes back to, which carries that
  frame's tick.

The message of `EKT_STATUS_TICK_NOT_ADVANCING` names both.

**Refusing bad rows (development builds).** Without flags a bad row fails
alone: it keeps its last decision, `rows_failed` counts it and
`out_row_status` says why. `EKT_THINK_STRICT` (flag bit 4) makes a bad
row refuse the whole call instead, before anything is decided: a row with
status 1 to 6 (it would fail, or names a legal verb outside the brain)
returns `EKT_STATUS_BAD_ROW` (20), and the message names the first such
row, its `npc_id` and the reason. Decisions, the life table and the
thinker's last tick are left as they were; `out_row_status`, when set, is
still filled (rows that are not bad read 0: "no legal verb" is known only
once a call decides). A row with no legal verb (7) is not a failure. On
`ekt_think_range` the flag refuses that range only. It changes no
decision of a call it lets through and is not recorded. The experimental
`ekt_thinker_set_strict` does the same for every call of a thinker, with
`EKT_STATUS_INVALID_ARGUMENT`.

`ekt_think_range(thinker, &args, first_row, row_count)` decides only that
range of the same args; any split, decided in any order on one thinker per
worker, writes the same bits as one call (tested with several splits in a
shuffled order, and with workers on threads sharing the output arrays: a
call touches only its range's entries). A life batch is decided by one
`ekt_think` call. A thinker has worker threads only when
`ekt_thinker_create` was given `threads` of 2 or more, or
`EKT_THREADS_PER_CORE` (`0` and `1` are the calling thread alone); they
split only a call with no
option set (`EktThinkReport::used_threads` says when they did); split any
other call with `ekt_think_range`.

A replay file's size and layout are not part of the ABI: only the
format number and the reader are. Replay format 13 (compact recordings,
`spec/replay-v13.md`) is what `ekt_replay_write` writes for logs without
format-14 squad/routine `RECT` options, and format 14 (`spec/replay-v14.md`)
when squad/routine `ThinkCall` options are recorded, both read by the same
`ekt_replay_check_file`; no function or struct changed for it.
Replays record `ekt_think` calls with every option through
`ekt_replay_record_think` (replay format 12 when the call used an option);
the older record calls (`ekt_replay_record`, `ekt_replay_record_life`,
experimental) refuse a call whose report has `think_options` set
(`EKT_STATUS_INVALID_ARGUMENT`).
`ekt_think`, `ekt_think_range` and the recording are allocation-free with
every option on (`tests/think_alloc.rs`,
`ekit-core/tests/thinker_alloc.rs`).

The earlier think calls stay declared (they are in v0.1.0) as
**deprecated** wrappers in `ekt_experimental.h` that run the same path:
`ekt_thinker_think_cpu` and `ekt_thinker_think_life` (in the core list
until this change), `ekt_thinker_think_budget` and
`ekt_thinker_think_compact`. The headers mark them
`EKT_DEPRECATED("...")` (a compiler warning where they are called; define
`EKT_NO_DEPRECATION_WARNINGS` before including to silence it).

### Left out on purpose

- **`ekt_sync_first_divergence`** (compare two sync files): a tool-side call,
  not something a game calls every tick. The Workbench and the `ekit-sync`
  crate do the comparison. The file it reads is specified
  (`spec/sync-v1.md`), so another tool can do the same.
- **`ekt_brain_hash`, `ekt_brain_rule_span`** (brain hash and source
  spans) and the attribution calls **`ekt_npc_hashes`**,
  **`ekt_thinker_row_inputs`**: tool-side, so experimental for now; the
  hash and span definitions are specified (brain-v1 section 18, aihash-v1
  section 4) so they can join the core later without changing. A rule id
  is positional (action, column, curve or `consider` index) and only
  valid together with the brain hash of the brain that produced it: a
  tool that keeps ids keeps the hash and compares it (`ekt_brain_hash`)
  before resolving; resolving against another brain is unsupported.
- **The budgeted crowd** (`ekt_crowd_*`, `ekt_thinker_think_budget`,
  `ekt_budget_apply`): it was in the pre-1.0 core tier, but a wall-clock
  budget decides how many rows a frame reaches, which is not repeatable, and
  `think_budget` still reads the clock (a known issue). `ekt_core.h` was
  never in a release, so moving it is not a break; the calls are unchanged
  in `ekt.h` and `ekt_experimental.h`.
- **`ekt_explain_row`** (re-decide one row alone and list every term): it
  was in the pre-1.0 core tier, but it cannot explain a call that used a
  1.0 option (candidates, outcomes, fixed-point rows), and nothing outside
  tests and examples called the C function. `EktThinkArgs::out_why` is the
  core explanation; `ekt_explain_row` and its `EktExplain*` structs stay in
  `ekt_experimental.h`, unchanged.
- **`ekt_brain_check_file`** (check a brain file without loading it):
  tool-side; a game loads the brain and reads the error.
- **`ekt_replay_record`, `ekt_replay_record_life`**: the record calls of
  the deprecated think calls. `ekt_replay_record_think` records every
  call they could, in the same file format. A program that includes only
  `ekt_core.h` does not see them (an implicit-declaration error in C):
  `ekt_replay_record(rp, tick, raw, stride, npcs, n, before, after, &rep)`
  after an `ekt_think` call becomes
  `ekt_replay_record_think(rp, &args, before, NULL, NULL)` with the same
  `args` (its `out_decisions` and `out_report` are the `after` and the
  report).
- **Name lookups beyond verbs** (`ekt_brain_feature_id` and the other
  `ekt_brain_*_id`): `ekt_brain_name_count` + `ekt_brain_name` cover them
  generically.

## What is experimental

Everything in `ekt_experimental.h`, including:

- the GPU tensor engine and GPU thinker (`ekt_engine_*`, `ekt_graph_*`,
  `ekt_plan_*`, `ekt_ticket_*`, `ekt_gpu_thinker_*`, `ekt_thinker_think_gpu`);
- the helper process (`ekt_remote_*`);
- training logs (`ekt_train_*`);
- census (`ekt_census_*`), the director's shares (`ekt_shares_*`);
- squads, schedules, needs and orders (`ekt_squads_*`,
  `ekt_thinker_think_squad`, `ekt_thinker_think_routine`, `ekt_order_*`,
  `ekt_lint_orders`, `ekt_replay_record_squad`, `ekt_replay_record_routine`);
- the crowd budget and priorities (`ekt_crowd_*`, `ekt_budget_*`);
- hot-swap slots (`ekt_slots_*`), perception and the memory table
  (`ekt_perceive_*`, `ekt_memory_*`), the planner's calls;
- console hooks (`ekt_set_allocator`, `ekt_set_log_callback`,
  `ekt_set_clock`) and the remaining thinker, brain, life and replay helpers.

**Exception, the allocator hooks:** `ekt_set_allocator` (with
`EktAllocator` and its callback types) and `ekt_memory_stats` (with
`EktMemoryStats`) are declared in `ekt_experimental.h`, but their
signatures and struct layouts will not change in any 1.x release; a change
would be a 2.0. The core header's promise that every allocation goes
through the game's allocator rests on them, so a game can build on them as
on the core (`tests/abi_layout.rs` pins both structs). The log and clock
hooks (`ekt_set_log_callback`, `ekt_set_clock`) stay ordinarily
experimental: the core reads no clock and never prints. A worker-thread
start hook is not part of 1.0; it can arrive later through a reserved word
of `EktAllocator`.

"Experimental" is a promise about the future, not a warning about quality:
these calls are tested like the rest. Until 1.0 ships, `scripts/check-abi.py`
still compares all of `ekt.h` with the last release, so nothing changes by
accident; after 1.0, a change to an experimental call is allowed in a minor
release and is listed in the changelog.

## Cargo features

The C library's default build is now **CPU-only**: `cargo build -p
ekit-ffi` gives `libekt` without `wgpu`, the shader compiler or the helper
client. The experimental parts with heavy dependencies are opt-in:

| Feature | Adds | Off: the calls |
|---|---|---|
| `gpu` | the GPU engine and GPU thinker (`wgpu`) | return `EKT_STATUS_UNSUPPORTED` |
| `remote` | the `ekt_remote_*` client for the `ekt-host` helper | return `EKT_STATUS_UNSUPPORTED` |
| `alloc-hooks` (default) | the library's global allocator behind `ekt_set_allocator` | — |

The header and the symbol list are the same in every build. The full
library, as before:

```sh
cargo build -p ekit-ffi --release --features gpu,remote
cargo build -p ekit-ffi -p ekit-remote --release --features ekit-ffi/gpu,ekit-ffi/remote   # + ekt-host
```

What ships does not change: the release workflows now pass
`--features ekit-ffi/gpu,ekit-ffi/remote` for the "full" archives and keep
`--no-default-features --features alloc-hooks` for the CPU-only ones, and
CI's GPU jobs (lavapipe, macOS, Windows) pass the same features so the GPU
and helper paths are tested as before.

Training is not a feature: `ekt_train_*` has no dependency to cut, and
compiling it out would turn calls that work in today's CPU-only library into
`EKT_STATUS_UNSUPPORTED`. It is experimental in the header only.

## Minimum Rust version

The minimum supported Rust version, 1.88, is for the CPU-only build of
`ekit-core`, `ekit-ffi` and `ekit-sync` (`--no-default-features --features
alloc-hooks`, what a game links; CI's MSRV job checks exactly that). The
GPU feature and `ekit-remote` (which always builds the GPU engine) need
Rust 1.90, which `ekit-remote` states as its `rust-version`.

## Changing the core

Adding, removing or renaming a core function is a decision, not a refactor:

1. change `docs/api-1.0-core.txt` and the table above;
2. if a type joins or leaves the core, change `CORE_TYPES` in
   `crates/ekit-ffi/tests/core_header.rs` and its `#[cfg(not(ekt_core_h))]`
   in `src/` (regenerate `ekt.h` with cbindgen 0.29.4);
3. regenerate the split headers:
   `EKT_WRITE_CORE_HEADER=1 cargo test -p ekit-ffi --no-default-features --test core_header`;
4. run `python3 scripts/check-core-api.py`.
