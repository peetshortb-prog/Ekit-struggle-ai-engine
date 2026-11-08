# The 1.0 C API: a small frozen core, everything else experimental

Ekit (product name Fatelock) promises that its C ABI does not break. That
promise is only worth something if it covers a surface small enough to keep
forever. `ekt.h` has 244 functions; nobody can promise all of them. So 1.0
splits the API in two:

| Header | What | Promise |
|---|---|---|
| `include/ekt_core.h` | **The 1.0 core**: 38 functions (cap: 40) | Covered by the ABI freeze. Signatures, struct layouts and behaviour stay while `EKT_ABI_VERSION` is 1. |
| `include/ekt_experimental.h` | Everything else (206 functions) | **Not covered by the ABI freeze.** Works and is tested, but may change or be removed in a later release (always announced in `CHANGELOG.md`). |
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
| Thinker (4 + 1 reserved) | `ekt_thinker_create`, `ekt_thinker_destroy`, `ekt_thinker_think_cpu`, `ekt_thinker_think_life`; reserved: `ekt_think` | The decision itself. `ekt_think` (step A2 of the 1.0 plan) will be the single think call taking an args struct; its slot is reserved under the cap now. Until it lands the two existing CPU think calls are the core ones. |
| Life (2) | `ekt_life_create`, `ekt_life_destroy` | Goals, plans and `remember` lines are part of the brain language; the life think call needs the table. |
| Hashes (3) | `ekt_decisions_hash`, `ekt_life_hash`, `ekt_memory_hash` | The lockstep checksum: peers compare one number per tick. The hash definitions (EKIT-AIHASH v1) are part of the contract, so the perception memory hash is core even though the memory table itself is experimental. |
| Explain (1) | `ekt_explain_row` | Why a row decided what it did: the data every debugger and the Workbench draw. |
| Replay (7) | `ekt_replay_create`, `ekt_replay_destroy`, `ekt_replay_record`, `ekt_replay_record_life`, `ekt_replay_write`, `ekt_replay_digest_file`, `ekt_replay_check_file` | Record, write, read and re-check a replay: the proof that decisions are bit-identical everywhere. |
| Sync tracer (9) | `ekt_sync_open`, `ekt_sync_close`, `ekt_sync_begin_tick`, `ekt_sync_end_tick`, `ekt_sync_record`, `ekt_sync_record_decisions`, `ekt_sync_describe_channel`, `ekt_sync_write`, `ekt_sync_write_file` | Most desyncs are in the game's own simulation, not the AI. Recording per-tick state next to the decisions is what finds them; describing a channel (its role: game state, inputs or AI, and its field names) is part of recording and is what lets a report say "not the AI". |

38 functions plus 1 reserved slot = 39 of 40. The core also holds the types
and constants these functions use (and only those): `EktStatus`,
`EktTraceReason`, the handles `EktBrain`, `EktAdapter`, `EktThinker`,
`EktLife`, `EktMemory`, `EktReplay`, `EktSyncLog`, the structs
`EktTensorView`, `EktNpcCandidates`, `EktDecision`, `EktTraceEntry`,
`EktThinkReport`, `EktModeState`, `EktExplainVerb`, `EktExplainTerm`,
`EktExplainReport`, `EktReplayReport`, and the `EKT_MAX_*`, `EKT_NAME_*`,
`EKT_REPLAY_MISMATCH_*`, sync flag and `EKT_SYNC_ROLE_*` constants. A test checks the core is
closed: `ekt_core.h` compiles alone.

### Left out on purpose

- **`ekt_sync_first_divergence` and `ekt_sync_report`** (compare two sync
  files; the report as text, with the culprit `EKT_SYNC_CULPRIT_*`):
  tool-side calls, not something a game calls every tick. The Workbench and
  the `ekit-sync` crate do the comparison. They can join the core when the
  `.ekitsync` file spec is frozen; there is 1 free slot.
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
