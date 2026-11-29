# Quickstart: your first decision in 10 minutes

You will build the Fatelock library, compile an 82-line C program that asks the
sample rifleman brain what one soldier should do, then change one weight in
the brain and watch the decision change. No GPU, no game, no engine plugin.

You need: Rust 1.88 or later (`rustup`), a C compiler, and a clone of this
repository. Every command below runs from the repository root. The commands
are Linux/macOS shell; Windows has its own section after step 2. Unfamiliar
words (pulse, brain, adapter, thinker) are in the [glossary](glossary.md).

## 1. Build the library (2-5 minutes)

```sh
cargo build -p ekit-ffi --release
```

The default build is the CPU-only `libekt`: no GPU engine and no helper
process (those are the opt-in features `gpu` and `remote`), with the same
header and the same functions as the full build (a GPU call answers
`EKT_STATUS_UNSUPPORTED`, "built without GPU support"). It is the library
every C example in `crates/ekit-ffi/examples/c` links. You get
`target/release/libekt.a` (static) and `target/release/libekt.so`
(`libekt.dylib` on macOS; Windows names are in the Windows section).

From a release archive instead of a clone: unpack it and run the commands
below from its folder, with `include` for `crates/ekit-ffi/include` and
`lib` for `target/release`. The program of step 2 is already there as
`examples/c/first_decision.c`, and the `static link:` line of
`BUILD-INFO.txt` lists the system libraries to put after the static
library.

## 2. Compile the first program (1 minute)

Save this as `first_decision.c` in the repository root:

```c
/* first_decision.c: one soldier, one decision, from the sample brain. */
#include <stdio.h>
#include <string.h>
#include "ekt_core.h"

static int fail(const char *what) {
    char msg[256];
    ekt_last_error_message(msg, sizeof msg);
    fprintf(stderr, "%s failed: %s\n", what, msg);
    return 1;
}

int main(int argc, char **argv) {
    const char *brain_path = argc > 1 ? argv[1] : "examples/sample_role.brain";
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL;
    EktThinker *thinker = NULL;
    EktNpcCandidates npc;
    EktDecision decision;
    EktThinkReport report;
    uint32_t row_status = 0;
    EktThinkArgs args = EKT_THINK_ARGS_INIT; /* every option off */
    uint32_t v;
    char name[64];
    size_t name_len = 0;
    /* The game's raw fields, in the adapter's order:
       health, rounds, cover_m, danger, objective. */
    const float fields[5] = {50.0f, 10.0f, 5.0f, 1.0f, 0.0f};

    if (ekt_brain_load_file(brain_path, &brain)) return fail("brain");
    if (ekt_adapter_load_file("examples/sample_role.adapter", brain, &adapter))
        return fail("adapter");
    /* up to 512 rows a call, 0 traced rows, 1 thread (the calling one) */
    if (ekt_thinker_create(brain, 512, 0, 1, &thinker)) return fail("thinker");

    memset(&npc, 0, sizeof npc);           /* reserved words must be 0 */
    npc.npc_id = 1;
    npc.last_verb_id = EKT_NO_ID;          /* not doing anything yet */
    npc.prev_verb_id = EKT_NO_ID;
    npc.target_ids[0] = 7;                 /* one enemy nominated */
    npc.target_mask = 0x1u;
    npc.waypoint_ids[0] = 50;              /* one place to go */
    npc.waypoint_mask = 0x1u;
    npc.legal_count = 4;                   /* every verb is legal */
    for (v = 0; v < 4; ++v) npc.legal_verbs[v] = v;
    memset(&decision, 0, sizeof decision);

    args.brain = brain;
    args.adapter = adapter;
    args.inputs.data = fields;             /* one row of 5 raw fields */
    args.inputs.len = 5;
    args.row_stride = 5;
    args.batch_rows = 1;
    args.npcs = &npc;
    args.out_decisions = &decision;
    args.state_version = 1;                /* the game's tick: it must advance */
    args.out_report = &report;             /* counts: decided, failed, ... */
    args.out_row_status = &row_status;     /* per row: decided, or why not */
    if (ekt_think(thinker, &args)) return fail("think");
    /* A call can succeed while rows fail (an infinite input, a reserved
       word set): a failed row keeps its last decision. A row whose scores
       overflowed (inputs near +-3e38) is decided, with a note, but not
       normally. Check every call: when rows_failed + rows_nonfinite ==
       batch_rows, no row at all was decided normally. */
    if (report.rows_failed + report.rows_nonfinite == args.batch_rows) {
        fprintf(stderr, "no row decided normally: %u failed, %u not finite "
                "(row status %u)\n", (unsigned)report.rows_failed,
                (unsigned)report.rows_nonfinite, (unsigned)row_status);
        return 1;
    }
    if (ekt_brain_name(brain, EKT_NAME_VERB, decision.action_id, name,
                       sizeof name, &name_len))
        return fail("name");
    printf("npc 1: %s (confidence %.2f), target %u, waypoint %u\n", name,
           (double)decision.score, (unsigned)decision.target_id,
           (unsigned)decision.waypoint_id);

    ekt_thinker_destroy(thinker);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    return 0;
}
```

Compile and link it against the static library (Linux):

```sh
cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
   first_decision.c target/release/libekt.a -lpthread -ldl -lm -o first_decision
```

On macOS the system libraries differ. This prints the exact ones the
static library needs on any platform; put them after `libekt.a`:

```sh
cargo rustc -p ekit-ffi --release --lib -- --print native-static-libs
```

The program uses the 1.0 call, `ekt_think`, and includes `ekt_core.h`, the
frozen core of the API ([api-1.0.md](api-1.0.md)); `ekt.h` holds the same
declarations plus the experimental ones.

### On Windows (MSVC)

Step 1 is the same in any prompt. It leaves three files in
`target\release\`: `ekt.lib` (the static library), `ekt.dll` and
`ekt.dll.lib` (the DLL's import library). A release's
`ekit-<tag>-windows-x86_64-cpu.zip` holds the same three under `lib\`, with
`ekt.h` under `include\`, if you would rather not build.

Static link, as CI does it. In an "x64 Native Tools Command Prompt for VS",
print the system libraries, then pass them after `ekt.lib`:

```bat
cargo rustc -p ekit-ffi --release --lib -- --print native-static-libs
cl /std:c11 /MD /I crates\ekit-ffi\include first_decision.c ^
   /link target\release\ekt.lib <the libraries printed above>
```

`/MD` matches the C runtime the Rust library is built against. To use the DLL instead, link `target\release\ekt.dll.lib` (no
extra libraries needed) and put `ekt.dll` next to `first_decision.exe`.
Run it as `first_decision.exe` in step 3.

`cl` is only on the PATH inside that prompt (or after running
`vcvars64.bat` in your own). With MinGW-w64 `gcc` instead (Git Bash, MSYS2),
link the DLL's import library; the static `ekt.lib` is built against the
MSVC runtime and does not link with gcc:

```sh
gcc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
    first_decision.c target/release/ekt.dll.lib -o first_decision.exe
cp target/release/ekt.dll .
```

## 3. Run it

```sh
./first_decision
```

```text
npc 1: flank (confidence 0.69), target 7, waypoint 50
```

What happened: the adapter turned the raw fields into features
(`health 50 -> hp_ratio 0.5`, `rounds 10 -> ammo_ratio 1.0`,
`cover_m 5 -> cover_dist 1.0`, `danger 1.0 -> threat_level 1.0`). Each
action in `examples/sample_role.brain` scored `bias + sum(feature *
weight)`: `flank` 2.75, `advance` 1.5, `flee` 0.5, `hold_cover` 0.0. The
softmax turned the scores into probabilities and gave `flank` 0.69. That
is the decision's `score`, its confidence. It is above the brain's
`confidence_threshold` (the lowest confidence it acts on) of 0.30, so the
supervisor let it through.

## 4. Change one weight, see the decision change

Copy the brain and make this soldier more afraid of danger: in the
`action flee` block, change `feature threat_level 1.5` to `5.0`.

```sh
cp examples/sample_role.brain my_soldier.brain
# edit my_soldier.brain by hand, or on Linux:
sed -i 's/^  feature threat_level 1.5$/  feature threat_level 5.0/' my_soldier.brain
./first_decision my_soldier.brain
```

```text
npc 1: flee (confidence 0.72), target 7, waypoint 50
```

`flee` now scores `-2.0 * 0.5 + 5.0 * 1.0 = 4.0`, above `flank`'s 2.75. Same
inputs, one number changed, a different decision, and it is the same
decision on every machine.

Now break it on purpose: misspell the feature (`feature threat_lvl 5.0`) and
run again:

```text
brain failed: brain line 76: unknown feature 'threat_lvl' (did you mean 'threat_level'?)
```

Errors name the line, and a misspelt name gets the nearest declared one.

## Troubleshooting

- **"built without the alloc-hooks feature".** The library was built with
  `--no-default-features`. Besides the GPU-free build you already have, that
  drops the `alloc-hooks` feature, so `ekt_set_allocator` (which
  `console_smoke.c` uses) answers with this error. Build as in step 1. A
  Rust program that links the `ekt` crate is the one case that wants it off
  (its own global allocator would collide).

## Where next

- Not sure which features your NPC needs? [npc-types.md](npc-types.md)
  maps thirteen kinds of NPC (guard, soldier, companion, villager, boss,
  RTS unit, director...) to the brain lines, inputs and rules for each.
- Write your own brain: [designer-guide.md](designer-guide.md). Try a curve
  (`feature threat_level 8.0 curve logistic mid=0.7 k=8`) or a veto
  (`consider ammo_ratio curve step at=0.2`).
- Wire it into a game: [integration.md](integration.md). The 1.0 core end
  to end from C (decide, hash, explain, sync trace, replay) is
  `crates/ekit-ffi/examples/c/core_smoke.c`:

  ```sh
  cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
     crates/ekit-ffi/examples/c/core_smoke.c target/release/libekt.a \
     -lpthread -ldl -lm -o target/ekt_core_smoke && ./target/ekt_core_smoke
  ```

  It ends with a line starting `ok: `. On macOS leave out `-ldl`. With
  MinGW-w64, link `target/release/ekt.dll.lib` in place of `libekt.a` and
  the `-l` libraries, and copy `ekt.dll` beside the program; with MSVC,
  build it as in the Windows section of step 2. From a release archive the
  same command reads `-I include examples/c/core_smoke.c lib/libekt.a`. `think_args.c` beside it shows every
  option of `ekt_think` (fixed-point rows, candidates, outcomes, why
  snapshots, ranges); `think_cpu.c` walks the experimental calls (life,
  hot-swap, budgets, squads) through the older, deprecated think calls.
- Record calls for a replay: `ekt_replay_create`, then after each
  `ekt_think` that returned OK, `ekt_replay_record_think(replay, &args,
  before, NULL, NULL)` (`before` = the decisions the call started from),
  and `ekt_replay_write` (see `core_fixed_point.c`). Porting a host written
  for an earlier release: `ekt_replay_record` is **not** in `ekt_core.h`
  (it records only the deprecated think calls and is declared in `ekt.h` /
  `ekt_experimental.h`); a program that includes `ekt_core.h` gets an
  implicit-declaration error for it. Replace the call with
  `ekt_replay_record_think`, which takes the same `EktThinkArgs` you gave
  `ekt_think` and writes the same file format.
- Start from your genre: [genres/README.md](genres/README.md) has a guide
  per kind of game (stealth, squad shooter, lockstep RTS, colony or life
  sim, companions, rollback fighting game, open-world crowds), each with a
  starter brain in `examples/genres/` that loads and that lint finds no
  fault in. The brains with goals or `remember` lines get lint's `life-only`
  note: it says those lines need a think call with a life table, which is
  how the guide uses them.
- What "same decision on every machine" means exactly:
  [determinism.md](determinism.md).
