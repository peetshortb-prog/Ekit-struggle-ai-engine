# Fatelock

Fatelock is a C library that decides what every NPC of a role does (verb,
target, waypoint) from one readable text file per role, inside the frame
budget you give it, and gives the same answer, bit for bit, on every machine.

It is for game and engine programmers who need NPC decisions that a
designer can tune, a build can test, and every machine reproduces.

Fatelock was called Ekit until 1.0.0-rc.1. The library, the tools and the
file types keep the `ekt` / `ekit` names (`libekt`, `ekt_*`, `ekit-ffi`,
`.ekreplay`).

**New here? [The 10-minute quickstart](docs/quickstart.md)** builds the
library, runs your first decision from C, and changes it by editing one
weight.

## Install and first call

Use it from any language that can call C: `#include "ekt.h"` (or
`ekt_core.h`, the frozen 1.0 core), link `libekt` (`ekt.dll`). Each tagged
release attaches prebuilt libraries for Windows, macOS and Linux
x86_64/ARM64 (full and CPU-only, with the header, the C examples and the
sample brains), and CPU-only ones for Android, iOS and WebAssembly. From
source (Rust 1.88 or later):

```sh
cargo build -p ekit-ffi --release                         # CPU-only libekt (default)
cc -std=c99 -I crates/ekit-ffi/include game.c target/release/libekt.a \
   -lpthread -ldl -lm                                     # Linux
```

```c
#include <stdio.h>
#include "ekt_core.h"

/* Every call that can fail returns an EktStatus; EKT_STATUS_OK (0) is success. */
#define CHECK(call)                                                    \
    do {                                                               \
        EktStatus s_ = (call);                                         \
        if (s_ != EKT_STATUS_OK) {                                     \
            char msg_[256];                                            \
            ekt_last_error_message(msg_, sizeof msg_);                 \
            fprintf(stderr, "%s: %s (%s)\n", #call,                    \
                    ekt_status_str((int32_t)s_), msg_);                \
            return 1;                                                  \
        }                                                              \
    } while (0)

/* Once, at load time: */
EktBrain *brain = NULL; EktAdapter *adapter = NULL; EktThinker *thinker = NULL;
CHECK(ekt_brain_load_file("soldier.brain", &brain));
CHECK(ekt_adapter_load_file("soldier.adapter", brain, &adapter));
CHECK(ekt_thinker_create(brain, 512, 32, 1, &thinker));  /* 1 thread */

/* Each tick: fill the rows (n NPCs, `fields` floats each) and npcs, then */
EktThinkReport report;
EktThinkArgs args = EKT_THINK_ARGS_INIT;          /* every option off */
args.brain = brain;
args.adapter = adapter;
args.inputs.data = rows;
args.inputs.len = (size_t)n * fields;
args.row_stride = fields;
args.batch_rows = n;
args.npcs = npcs;                  /* sorted by npc_id */
args.out_decisions = decisions;    /* in: last tick's, out: this tick's */
args.out_report = &report;         /* counts: decided, failed, ... */
args.state_version = tick;         /* must advance from call to call */
CHECK(ekt_think(thinker, &args));
/* OK means the call ran. A row can still fail alone (an infinite input)
   and keep its last decision; per-row codes: args.out_row_status. */
if (report.rows_failed + report.rows_nonfinite == args.batch_rows) {
    fprintf(stderr, "no row decided normally\n");
    return 1;
}
```

`ekt_think` is the one think call of the 1.0 API (`ekt_core.h`,
[docs/api-1.0.md](docs/api-1.0.md)); the older `ekt_thinker_think_*` calls
are deprecated. Walk-throughs: `crates/ekit-ffi/examples/c/core_smoke.c`
(the 1.0 core end to end) and `think_args.c` (every option of `ekt_think`).

## Why use it

Think of it as decision QA for game AI:

- **Same bits everywhere.** The CPU decision path uses only exactly
  specified math, including its own `exp`. Ids, scores and traces are the
  same on Windows, macOS and Linux, x86_64 and ARM, at any thread count.
- **Checked in CI.** A battle recorded on Linux re-decides to the same bits
  on macOS ARM, Windows, Linux ARM64 and WebAssembly; Android and iOS build
  in CI ([platform tiers](docs/determinism.md#platform-tiers)). The
  contract, and what it does not cover:
  [docs/determinism.md](docs/determinism.md).
- **Replays.** The game records its calls into a `.ekreplay` file. Any
  machine re-decides it bit for bit (`ReplayFile::replay`, `ekt_replay_*`),
  life (goals, plans, remembered events) included. A player's bug report
  reproduces on the developer's PC.
- **Lockstep.** Every client can run the AI. A per-tick AI hash and a
  4-peer lockstep / rollback demo show it ([docs/lockstep.md](docs/lockstep.md)).
- **Regression tests.** A recorded battle is a test: a changed weight shows
  up as the first differing row.
- **One text brain per role.** Utility scores with response curves, a
  supervisor (legal verbs, safe and survive actions, interrupts),
  playstyles, goals with fixed plans or short plans a bounded,
  deterministic planner finds at runtime (`plan auto`), verb x target
  scoring, vetoes, commitment timing, memory, composition (`include`,
  `const`, `override`), and a lint.
- **Frame-safe.** Budgeted crowds with priority and starvation protection,
  budget shares between roles, squad followers that cost nothing, and
  hot-swap that replays held-out rows before a new brain goes live. No heap
  allocation per call.
- **CPU first.** The CPU-only build has no GPU dependencies. An optional,
  experimental GPU path and helper process exist for very large crowds; the
  engine measures on the player's machine whether the GPU pays off
  ([MEASUREMENTS.md](MEASUREMENTS.md)).

## A taste of a brain

```text
# soldier.brain: one file decides what every soldier does.
brain_version = 1
schema_version = 1                   # the game field layout this file expects
confidence_threshold = 0.30          # unsure? fall back to safe_action
switch_cost = 1.0                    # don't flicker between close scores
safe_action = hold_cover
survive_action = flee                # forced while the game raises an interrupt
features = hp_ratio, ammo_ratio, cover_dist, threat_level, goal_progress
target_features = distance, threat

action hold_cover
  bias 0.5
  feature cover_dist -1.0
  keep_bonus 0.5                     # once in cover, stay a little

action advance
  feature ammo_ratio 2.0
  feature goal_progress 2.0
  target distance -0.5               # each verb picks its own best target
  consider ammo_ratio curve points 0:0 0.3:1   # no ammo: never advance

action flank
  feature cover_dist 1.5
  target threat -1.0                 # flank the least dangerous enemy
  min_commit 3                       # a flank is never cut short

action flee
  feature hp_ratio -2.0
  feature threat_level 8.0 curve logistic mid=0.7 k=8   # fear kicks in, then saturates
  switch_cost 0.2                    # cheap to start running
```

Each action scores `bias + sum(feature * weight)`; a supervisor then applies
the game's legal verbs, low-confidence fallback and interrupts. Errors name
the line: `brain line 42: unknown curve 'logistc'`. Every designer line in
one file: `examples/showcase_soldier.brain`.
Ready-to-use role brains (worker, soldier, archer, cavalry, guard,
villager, ruler, companion, wildlife, boss), each with its adapter:
`gallery/` ([index](gallery/index.md)); one soldier brain played as six
measured personalities: [gallery/personalities](gallery/personalities/README.md).
Two complete samples, a stealth guard and a companion, each in a small
scripted level with a recorded replay and designer checks:
[docs/samples.md](docs/samples.md).

## Guides

| you are | read |
|---|---|
| choosing features for an NPC | [docs/npc-types.md](docs/npc-types.md): guard, soldier, squad leader, companion, villager, shopkeeper, crowd, boss, wildlife, RTS unit, faction AI, AI director: what to sense, which brain lines, which rules prove it, where to start |
| a designer writing brains | [docs/designer-guide.md](docs/designer-guide.md): actions, features, curves, supervisor, styles, targets, goals and plans, errors and lint |
| a programmer wiring it in | [docs/integration.md](docs/integration.md): the C API, threading, budgets and crowds, replays, hot-swap; GPU and helper process (experimental) |
| spawning hundreds of NPCs that differ | [docs/census.md](docs/census.md): a seeded `.census` spec deals per-NPC parameters, styles and archetypes, the same population on every machine |
| adding senses to guards or companions | [docs/perception.md](docs/perception.md): deterministic vision, hearing, suspicion and last-known-position memory that write plain feature columns |
| relying on replays or lockstep | [docs/determinism.md](docs/determinism.md): exactly what is bit-identical, how it is tested, what the host must not do; [docs/desync-check.md](docs/desync-check.md): check it on your own hardware; [docs/lockstep.md](docs/lockstep.md): per-tick hashes and rollback |
| hunting a desync in your own simulation | [docs/sync-tracer.md](docs/sync-tracer.md): record any game state per tick (positions, RNG, physics) and get the first tick, channel, entity and byte where two machines part ways; no Fatelock AI required |
| looking for a complete example | [docs/samples.md](docs/samples.md): a stealth guard (alert levels, perception) and a companion (goals, memory, familiarity), each a runnable level with a replay and `.checks`; [gallery/personalities](gallery/personalities/README.md): six personalities from one brain, measured |
| pacing a whole level | [docs/samples-director.md](docs/samples-director.md): an AI director sample (Left 4 Dead-style build-up, peak, relax) from one brain row, with a guaranteed rhythm, tests and Workbench checks |
| starting a game of a known genre | [docs/genres/](docs/genres/README.md): one guide each for stealth, squad shooters, lockstep RTS, colony and life sims, companions, rollback fighting games and open-world crowds, with a starter brain, the per-tick loop, `.checks` rules and pitfalls |
| deciding whether to use it | [docs/when-not-to-use.md](docs/when-not-to-use.md): where a behaviour tree or StateTree is the better tool |
| shipping on a console | [docs/consoles.md](docs/consoles.md): the game's allocator, log sink and clock, no threads or files on the decision path, panics, building with a console SDK |
| curious about the GPU engine | [docs/gpu-engine.md](docs/gpu-engine.md): ring buffer, kernels, budgets and caps (experimental) |

Words such as pulse, brain, adapter and thinker are defined in the
[glossary](docs/glossary.md).

Also: [MEASUREMENTS.md](MEASUREMENTS.md),
[CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md),
[SECURITY.md](SECURITY.md).

## Specifications and conformance

The brain language, the decision math (down to the engine's own `exp`), the
replay and binary brain formats, the perception helpers and the lockstep
hash are written down as specifications in [`spec/`](spec/README.md), so
anyone can implement them and make the same decisions bit for bit. This
engine is the reference implementation. The [conformance suite](conformance/README.md)
(236 language-neutral JSON vectors and replay files, suite 2.6.0, generated by the
reference engine and checked in CI on every platform) and the `certify`
tool (`cargo run -p ekit-ffi --example certify -- --lib <your library>`)
test an implementation's C library and write a report ready to be signed
for the "Fatelock Verified" mark.

- [`spec/brain-v1.md`](spec/brain-v1.md): the text brain language (grammar, keywords, considerations scoring, modes, limits, errors, `min_format`, `include` / `const` / `override`)
- [`spec/decision-math-v3.md`](spec/decision-math-v3.md): how a decision is computed, operation by operation
- [`spec/replay-v11.md`](spec/replay-v11.md): the replay file and the binary brain, byte by byte
- [`spec/replay-v12.md`](spec/replay-v12.md) and [`spec/replay-v13.md`](spec/replay-v13.md): the `ekt_think` record (format 12) and the compact recording that `ekt_replay_write` writes today (format 13)
- [`spec/perception-v1.md`](spec/perception-v1.md): the perception and memory helpers
- [`spec/aihash-v1.md`](spec/aihash-v1.md): the lockstep hash (EKIT-AIHASH v1)

## Layout

```
spec/          the specifications (brain language, decision math, file formats)
conformance/   the conformance suite: manifest.json, vectors/
crates/
  ekit-core/   brains, CPU thinker, crowd, goals, replay, hot-swap; with the
               `gpu` feature also the wgpu context, ring buffer and executor
  ekit-ffi/    C ABI over ekit-core (libekt: cdylib + staticlib), headers include/ekt.h
               (full), include/ekt_core.h (the frozen 1.0 core, docs/api-1.0.md) and
               include/ekt_experimental.h (the rest, not covered by the ABI freeze)
  ekit-remote/ optional helper process: ekt-host binary + client over shared memory
  ekit-sync/   sync tracer: per-tick hashes of any game state, .ekitsync files, first divergence
examples/      sample brains and adapters (sample_role, showcase_soldier, diplomat, roles/),
               the runnable samples (samples/stealth, samples/companion,
               samples/director: the AI director sample) and genres/ (the
               genre guides' starter brains)
gallery/       ready-to-use role brains with adapters and READMEs, and the
               personalities showcase
docs/          the guides above
```

Pinned: `wgpu = 30.0.1`. MSRV: Rust 1.88 for the CPU library (`--no-default-features`); the GPU feature needs Rust 1.90. C ABI 1, frozen (see
[integration.md](docs/integration.md#9-stability-c-abi-1)).

## Build and test

```sh
cargo check --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo fmt --check
```

The `ekit-ffi` GPU and helper paths are opt-in features; CI tests them with
`cargo test --workspace --features ekit-ffi/gpu,ekit-ffi/remote`. GPU tests skip (print `SKIP`) when no adapter exists. Set `EKT_REQUIRE_GPU=1`
to make a missing adapter fail instead. On headless Linux, Mesa's lavapipe
works: `apt install mesa-vulkan-drivers`. CPU-only:
`cargo test -p ekit-core` and `cargo test -p ekit-ffi --no-default-features`.

**Releases.** Pushing a tag `vX.Y.Z` runs `.github/workflows/release.yml`,
which builds Linux (x86_64, aarch64), Windows x86_64 and a macOS universal
binary, full and CPU-only, plus CPU-only Android, iOS and WebAssembly, and
drafts a GitHub release with `ekit-<version>-<target>.tar.gz` (`.zip` on
Windows: the library, `include/ekt.h`, `ekt_core.h` and `ekt_experimental.h`, the `ekt-host` helper
in full builds, the C examples, the sample brains, these docs and
`BUILD-INFO.txt`), `SHA256SUMS`, a CycloneDX SBOM and build-provenance
attestations. Versioning, the release checklist and the signing secrets:
[docs/releasing.md](docs/releasing.md).

**Measurements.** `cargo run --release -p ekit-core --example think_bench`
prints this machine's CPU thinker throughput (ns per NPC row at several
batch sizes and thread counts) and needs no GPU build.
`cargo run --release -p ekit-core --features gpu --example measure` prints
a Markdown report of the CPU thinker (ns per decision, 1 thread and one per
core), GPU warmup and measured CPU/GPU cutoff, with the adapter named (it
drives the GPU engine, so it needs the `gpu` feature); CI posts that report
from its Linux (lavapipe) and macOS (Apple GPU) runners as a notice
annotation on every run. Recorded numbers, each with its machine and date:
[MEASUREMENTS.md](MEASUREMENTS.md). Measurements beside
a real game, still in progress:
[docs/case-study-bannerlord.md](docs/case-study-bannerlord.md).

**C header.** `include/ekt.h` is generated; regenerate it after changing the
FFI:

```sh
cargo install cbindgen --version 0.29.4 --locked
(cd crates/ekit-ffi && cbindgen --config cbindgen.toml --crate ekit-ffi --output include/ekt.h)
```

## Workbench

The Fatelock Workbench holds the designer tools, in the separate
`ekit-workbench` repository (commercial, see Licence). It builds on the replay files: a
decision viewer, and designers' rules (`.checks`) that run as pass/fail
decision tests in CI.

## Licence

Copyright (c) 2026 Suah Peters.

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. Both allow use in closed-source and console games; keep the
copyright notice and the licence text with the library.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in this project by you, as defined in the
Apache-2.0 license, shall be dual licensed as above, without any additional
terms or conditions. Contributors sign the [CLA](CLA.md) once (a bot asks on
the first pull request; see [CONTRIBUTING.md](CONTRIBUTING.md)).

The Fatelock Workbench is a separate commercial product and is not
covered by this licence.
