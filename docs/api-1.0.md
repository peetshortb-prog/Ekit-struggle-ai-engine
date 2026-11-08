# The 1.0 C API: a small frozen core, everything else experimental

Ekit (product name Fatelock) promises that its C ABI does not break. That
promise is only worth something if it covers a surface small enough to keep
forever. `ekt.h` has 242 functions; nobody can promise all of them. So 1.0
splits the API in two:

| Header | What | Promise |
|---|---|---|
| `include/ekt_core.h` | **The 1.0 core**: 37 functions (cap: 40) | Covered by the ABI freeze. Signatures, struct layouts and behaviour stay while `EKT_ABI_VERSION` is 1. |
| `include/ekt_experimental.h` | Everything else (205 functions) | **Not covered by the ABI freeze.** Works and is tested, but may change or be removed in a later release (always announced in `CHANGELOG.md`). |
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
| Brain (7) | `ekt_brain_load`, `ekt_brain_load_file`, `ekt_brain_check_file`, `ekt_brain_destroy`, `ekt_brain_verb_id`, `ekt_brain_name_count`, `ekt_brain_name` | Load, check (for tools and CI) and unload a brain; map names to ids and back. |
| Adapter (2) | `ekt_adapter_load_file`, `ekt_adapter_destroy` | The game's numbers become the brain's features. |
| Thinker (4) | `ekt_thinker_create`, `ekt_thinker_destroy`, `ekt_think`, `ekt_think_range` | The decision itself: one think call taking an args struct (`EktThinkArgs`, see below), and its range form so a game's job system can split a batch. |
| Life (2) | `ekt_life_create`, `ekt_life_destroy` | Goals, plans and `remember` lines are part of the brain language; `ekt_think` reads the table when given one. |
| Hashes (3) | `ekt_decisions_hash`, `ekt_life_hash`, `ekt_memory_hash` | The lockstep checksum: peers compare one number per tick. The hash definitions (EKIT-AIHASH v1) are part of the contract, so the perception memory hash is core even though the memory table itself is experimental. |
| Explain (1) | `ekt_explain_row` | Why a row decided what it did: the data every debugger and the Workbench draw. |
| Replay (7) | `ekt_replay_create`, `ekt_replay_destroy`, `ekt_replay_record`, `ekt_replay_record_life`, `ekt_replay_write`, `ekt_replay_digest_file`, `ekt_replay_check_file` | Record, write, read and re-check a replay: the proof that decisions are bit-identical everywhere. |
| Sync tracer (8) | `ekt_sync_open`, `ekt_sync_close`, `ekt_sync_begin_tick`, `ekt_sync_end_tick`, `ekt_sync_record`, `ekt_sync_record_decisions`, `ekt_sync_write`, `ekt_sync_write_file` | Most desyncs are in the game's own simulation, not the AI. Recording per-tick state next to the decisions is what finds them. |

37 functions, no reserved slot: 37 of 40. The core also holds the types
and constants these functions use (and only those): `EktStatus`,
`EktTraceReason`, the handles `EktBrain`, `EktAdapter`, `EktThinker`,
`EktLife`, `EktMemory`, `EktReplay`, `EktSyncLog`, the structs
`EktTensorView`, `EktNpcCandidates`, `EktDecision`, `EktTraceEntry`,
`EktThinkReport`, `EktModeState`, `EktExplainVerb`, `EktExplainTerm`,
`EktExplainReport`, `EktReplayReport`, `EktThinkArgs`, `EktCandidate`,
`EktCandidateRun`, `EktWhy`, `EktWhyVerb`, `EktWhyTerm`, `EktWhyVeto`,
`EktSourceSpan`, and the `EKT_MAX_*`, `EKT_NAME_*`, `EKT_REPLAY_MISMATCH_*`,
`EKT_INPUT_*`, `EKT_OUTCOME_*`, `EKT_WHY_*` and sync flag constants. A test checks the core is
closed: `ekt_core.h` compiles alone.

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
| `out_why`, `why_size` | **Why snapshot**: per row a fixed-size, versioned `EktWhy`: the top 4 verbs with probability, logit and its parts (bias, target, switch, mode, the rest), each verb's largest terms, the vetoes that fired and why, mode, style, reason. Source spans are reserved (0) until brains carry source maps. |

`ekt_think_range(thinker, &args, first_row, row_count)` decides only that
range of the same args; any split, decided in any order on one thinker per
worker, writes the same bits as one call (tested with several splits in a
shuffled order, and with workers on threads sharing the output arrays: a
call touches only its range's entries). A life batch is decided by one
`ekt_think` call. A thinker's own worker threads split only a call with no
option set (`EktThinkReport::used_threads` says when they did); split any
other call with `ekt_think_range`.

Replays don't yet record the `ekt_think` options: recording a call that
used candidates, outcomes or fixed-point rows is refused
(`EKT_STATUS_INVALID_ARGUMENT`; the call's report flags it in
`think_options`). Life and why calls record as before. Both are
allocation-free with every option on (`tests/think_alloc.rs`,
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
  crate do the comparison. It can join the core when the `.ekitsync` file
  spec is frozen; there are 3 free slots.
- **The budgeted crowd** (`ekt_crowd_*`, `ekt_thinker_think_budget`,
  `ekt_budget_apply`): it was in the pre-1.0 core tier, but a wall-clock
  budget decides how many rows a frame reaches, which is not repeatable, and
  `think_budget` still reads the clock (a known issue). `ekt_core.h` was
  never in a release, so moving it is not a break; the calls are unchanged
  in `ekt.h` and `ekt_experimental.h`.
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
  (`ekt_perceive_*`, `ekt_memory_*` except the hash);
- console hooks (`ekt_set_allocator`, `ekt_set_log_callback`,
  `ekt_set_clock`) and the remaining thinker, brain, life and replay helpers.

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

## Changing the core

Adding, removing or renaming a core function is a decision, not a refactor:

1. change `docs/api-1.0-core.txt` and the table above;
2. if a type joins or leaves the core, change `CORE_TYPES` in
   `crates/ekit-ffi/tests/core_header.rs` and its `#[cfg(not(ekt_core_h))]`
   in `src/` (regenerate `ekt.h` with cbindgen 0.29.4);
3. regenerate the split headers:
   `EKT_WRITE_CORE_HEADER=1 cargo test -p ekit-ffi --no-default-features --test core_header`;
4. run `python3 scripts/check-core-api.py`.
