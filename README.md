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

Any language that can call C: include `ekt_core.h` (the frozen 1.0 core) or
`ekt.h` (everything), link `libekt` (`ekt.dll`). Releases attach prebuilt
libraries for Windows, macOS and Linux x86_64/ARM64 (full and CPU-only, with
headers, C examples and sample brains) and CPU-only ones for Android, iOS
and WebAssembly. Build from source (Rust 1.88 or later):

```sh
cargo build -p ekit-ffi --release        # CPU-only libekt (default)
cc -std=c99 -I crates/ekit-ffi/include hello_brain.c target/release/libekt.a -lpthread -ldl -lm
```

A complete first program. Every call that can fail returns an `EktStatus`;
0 (`EKT_STATUS_OK`) is success, and `ekt_last_error_message` says why not:

```c
/* hello_brain.c: load a brain, its adapter and a thinker; check every call. */
#include <stdio.h>
#include "ekt_core.h"

static int fail(const char *what) {
    char msg[256];
    ekt_last_error_message(msg, sizeof msg);
    fprintf(stderr, "%s failed: %s\n", what, msg);
    return 1;
}

int main(void) {
    EktBrain *brain = NULL; EktAdapter *adapter = NULL; EktThinker *thinker = NULL;
    uint32_t verbs = 0;
    if (ekt_brain_load_file("examples/sample_role.brain", &brain)) return fail("brain");
    if (ekt_adapter_load_file("examples/sample_role.adapter", brain, &adapter)) return fail("adapter");
    if (ekt_thinker_create(brain, 512, 0, 1, &thinker)) return fail("thinker");
    if (ekt_brain_name_count(brain, EKT_NAME_VERB, &verbs)) return fail("verbs");
    printf("sample_role.brain: %u verbs\n", (unsigned)verbs);
    ekt_thinker_destroy(thinker); ekt_adapter_destroy(adapter); ekt_brain_destroy(brain);
    return 0;
}
```

Then, each tick, one `ekt_think` call decides the whole batch (the
quickstart's [`first_decision.c`](docs/quickstart.md#2-compile-the-first-program-1-minute)
does it for one soldier):

```c
EktThinkReport report;
EktThinkArgs args = EKT_THINK_ARGS_INIT;        /* every option off */
args.brain = brain;  args.adapter = adapter;
args.inputs.data = rows;  args.inputs.len = (size_t)n * fields;  /* n NPCs, `fields` floats each */
args.row_stride = fields;  args.batch_rows = n;
args.npcs = npcs;                               /* sorted by npc_id */
args.out_decisions = decisions;                 /* in: last tick's, out: this tick's */
args.out_report = &report;  args.state_version = tick;  /* tick must advance */
if (ekt_think(thinker, &args)) return fail("think");
/* OK means the call ran; a row can still fail alone and keep its last decision. */
if (report.rows_failed + report.rows_nonfinite == args.batch_rows) return 1;  /* none decided */
```

`ekt_think` is the one think call of the 1.0 API
([docs/api-1.0.md](docs/api-1.0.md)); the older `ekt_thinker_think_*` calls
are deprecated. Walk-throughs: `crates/ekit-ffi/examples/c/core_smoke.c`
(the 1.0 core end to end) and `think_args.c` (every option of `ekt_think`).
C ABI 1 is frozen ([integration.md](docs/integration.md#9-stability-c-abi-1)).

## Why use it: decision QA for game AI

- **Same bits everywhere**: exactly specified math (its own `exp`) on Windows, macOS, Linux, x86_64 and ARM, any thread count.
- **Checked in CI**: a battle recorded on Linux re-decides to the same bits on macOS ARM, Windows, Linux ARM64 and WebAssembly; Android and iOS build ([platform tiers](docs/determinism.md#platform-tiers); the contract and its limits: [docs/determinism.md](docs/determinism.md)).
- **Replays**: the game records its calls into a `.ekreplay` file that re-decides bit for bit on any machine (`ReplayFile::replay`, `ekt_replay_*`), life (goals, plans, remembered events) included, so a player's bug report reproduces on the developer's PC.
- **Lockstep**: every client can run the AI; a per-tick AI hash and a 4-peer lockstep / rollback demo show it ([docs/lockstep.md](docs/lockstep.md)).
- **Regression tests**: in a recorded battle, a changed weight shows up as the first differing row.
- **One text brain per role**: utility scores with response curves, a supervisor (legal verbs, safe and survive actions, interrupts), playstyles, goals with fixed plans or a bounded, deterministic planner (`plan auto`), verb x target scoring, vetoes, commitment timing, memory, composition (`include`, `const`, `override`), and a lint.
- **Frame-safe**: budgeted crowds with priority and starvation protection, budget shares between roles, squad followers that cost nothing, hot-swap that replays held-out rows before a new brain goes live, no heap allocation per call.
- **CPU first**: the CPU-only build has no GPU dependencies; an optional, experimental GPU path and helper process for very large crowds measure on the player's machine whether the GPU pays off ([MEASUREMENTS.md](MEASUREMENTS.md)).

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
target_features = distance

action hold_cover
  bias 0.5
  feature cover_dist -1.0
  keep_bonus 0.5                     # once in cover, stay a little

action advance
  feature ammo_ratio 2.0
  feature goal_progress 2.0
  target distance -0.5               # each verb picks its own best target
  consider ammo_ratio curve points 0:0 0.3:1   # no ammo: never advance

action flee
  feature hp_ratio -2.0
  feature threat_level 8.0 curve logistic mid=0.7 k=8   # fear kicks in, then saturates
  switch_cost 0.2                    # cheap to start running
```

Each action scores `bias + sum(feature * weight)`; a supervisor then applies
the game's legal verbs, low-confidence fallback and interrupts. Errors name
the line: `brain line 42: unknown curve 'logistc'`. Every designer line
(`min_commit`, target scoring and the rest) is in `examples/showcase_soldier.brain`.
Ready-to-use role brains with adapters (worker, soldier, archer, cavalry, guard,
villager, ruler, companion, wildlife, boss): [gallery/](gallery/index.md); one
soldier as six measured [personalities](gallery/personalities/README.md); a stealth
guard and a companion in scripted levels with replays and checks: [docs/samples.md](docs/samples.md).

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

Also: [MEASUREMENTS.md](MEASUREMENTS.md) (and [first measurements in a real game](docs/case-study-bannerlord.md)), [CHANGELOG.md](CHANGELOG.md),
[CONTRIBUTING.md](CONTRIBUTING.md) (building, testing, releasing, the
repository layout), [SECURITY.md](SECURITY.md).

## Specifications and conformance

Everything that fixes a decision is specified in [`spec/`](spec/README.md),
so anyone can implement it and make the same decisions bit for bit; this
engine is the reference implementation. The [conformance suite](conformance/README.md)
(236 language-neutral JSON vectors and replay files, suite 2.6.0, generated by the
reference engine and checked in CI on every platform) and the `certify`
tool (`cargo run -p ekit-ffi --example certify -- --lib <your library>`)
test an implementation's C library and write a report ready to be signed
for the "Fatelock Verified" mark.

The documents and their versions are listed in [spec/README.md](spec/README.md).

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
