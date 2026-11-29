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
    /* up to 512 rows a call, 0 traced rows, 1 thread (the calling one) */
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

## Why use it

- **Same bits everywhere**: Windows, macOS, Linux, x86_64, ARM and WebAssembly, checked in CI.
- **Replays**: a player's bug report re-decides bit for bit on the developer's PC.
- **Regression tests**: a changed weight shows up as the first differing row.
- **Lockstep**: every client can run the AI; a per-tick hash catches a desync.
- **Frame-safe**: decides within your frame budget, with no heap allocation per call.

Every feature, with links: [docs/features.md](docs/features.md).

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
| choosing features for an NPC | [docs/npc-types.md](docs/npc-types.md): thirteen NPC types, what each needs |
| a designer writing brains | [docs/designer-guide.md](docs/designer-guide.md): every brain line, errors and lint |
| a programmer wiring it in | [docs/integration.md](docs/integration.md): the C API, threads, budgets, replays |
| comparing what it does | [docs/features.md](docs/features.md): every feature, one line each |
| spawning hundreds of NPCs that differ | [docs/census.md](docs/census.md): seeded per-NPC parameters and styles |
| adding senses to guards or companions | [docs/perception.md](docs/perception.md): vision, hearing, suspicion, memory |
| relying on replays or lockstep | [docs/determinism.md](docs/determinism.md), [desync-check.md](docs/desync-check.md), [lockstep.md](docs/lockstep.md) |
| hunting a desync in your own simulation | [docs/sync-tracer.md](docs/sync-tracer.md): the first tick and byte where machines differ |
| looking for a complete example | [docs/samples.md](docs/samples.md) and [gallery/personalities](gallery/personalities/README.md) |
| pacing a whole level | [docs/samples-director.md](docs/samples-director.md): an AI director sample |
| starting a game of a known genre | [docs/genres/](docs/genres/README.md): seven genre guides with starter brains |
| deciding whether to use it | [docs/when-not-to-use.md](docs/when-not-to-use.md): when a behaviour tree fits better |
| shipping on a console | [docs/consoles.md](docs/consoles.md): allocator, log sink, clock, no threads |
| curious about the GPU engine | [docs/gpu-engine.md](docs/gpu-engine.md): the experimental GPU path |

Words such as pulse, brain, adapter and thinker are defined in the
[glossary](docs/glossary.md).

Also: [MEASUREMENTS.md](MEASUREMENTS.md) (and [first measurements in a real game](docs/case-study-bannerlord.md)), [CHANGELOG.md](CHANGELOG.md),
[CONTRIBUTING.md](CONTRIBUTING.md) (building, testing, releasing, the
repository layout), [SECURITY.md](SECURITY.md).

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

## Specifications and conformance

The brain language, the decision math and the file formats are specified
in [`spec/`](spec/README.md); this engine is the reference implementation.
What squad, routine and planner lines do to a decision is not yet
specified; for those the reference engine's behaviour is normative. The
[conformance suite](conformance/README.md) (245 vectors, suite 2.8.0) and
the `certify` tool test an implementation's C library and write a report
ready to be signed for the "Fatelock Verified" mark.
