# Fatelock in lockstep and rollback games

A lockstep game (most RTS, many fighting and co-op games) sends only player
inputs over the network and has every peer simulate the whole world. That
works only if every peer computes the same bits from the same inputs, every
tick, for the whole match. Fatelock's decision path is built for exactly that:
given the same brain, adapter, rows and candidates, every machine decides the
same verb, target, waypoint and score bits (see
[determinism.md](determinism.md), and [desync-check.md](desync-check.md)
for checking a target yourself).

This page says what the game has to do so it stays that way, what to
snapshot for rollback, and how to check it every tick with the AI state hash.
The demo in `examples/lockstep/` does all of it with 200 units and 4 peers;
`crates/ekit-ffi/examples/cpp/lockstep.cpp` shows the core of it from C++
with 5,000 units (below).

The AI state hash covers what passes through the decision engine. Most
desyncs start in the game's own simulation (positions, RNG, entity counts,
physics): record those with the sync tracer ([sync-tracer.md](sync-tracer.md)),
put the AI's decisions on a channel of the same log, and compare two peers'
`.ekitsync` files down to the tick, channel, entity and byte.

## The demo

```text
cargo run --release -p ekit-core --example lockstep                  # lockstep, 4 peers, 10,000 ticks
cargo run --release -p ekit-core --example lockstep -- --perturb 5000
cargo run --release -p ekit-core --example lockstep -- --rollback
cargo run --release -p ekit-core --example lockstep -- --cross-platform hashes.log
```

Each peer is a thread running the same toy battle: 200 units in two teams,
integer physics (positions in centimetres, integer square roots), and Fatelock
deciding every unit every tick with `examples/sample_role.brain` (four
verbs, verb x target scoring over the four nearest enemies, two styles,
goals with plans, and an interrupt below 35 health), a `LifeTable` per peer
for the goals. Each player sends a scripted command stream (a rally point
and a stance, changed every 9 to 25 ticks). Peers exchange **only those
inputs**, never AI state; every input message also carries the sender's AI
state hash of the previous tick, so each peer checks every other peer.

| mode | what happens | result on Linux x86_64 |
|---|---|---|
| default | lockstep with a 2-tick input delay | 10,000 ticks, 0 desyncs, all 4 peers agree on every tick |
| `--perturb T` | peer 3 reads player 0's command for tick `T` 1 cm off (an input bug) | desync found at exactly tick `T`, before any later tick runs; prints the first differing unit and both peers' decisions |
| `--rollback` | no input delay, remote inputs 0 to 6 ticks late, predicted until they arrive, re-simulated from snapshots | about 7,000 rollbacks and 22,000 re-simulated ticks over 4 peers; every final decision of every tick bit-identical to the plain run |
| `--cross-platform F` | writes the per-tick hash log | the same file on every OS; CI diffs Linux against Windows |

`--perturb` prints something like:

```text
DESYNC detected at tick 5000 (perturbed tick 5000): peer 0,1,2 hash 0x31a4...; peer 3 hash 0x9dfd...
  first differing NPC: unit 0 (player 0, team 0); 46 of 200 rows differ
    peer 0: flee (verb_id 1) target 45 waypoint none score 0.862646 (bits 0x3f5cd658)
    peer 3: flee (verb_id 1) target 45 waypoint none score 0.862646 (bits 0x3f5cd65a)
```

The two decisions print the same to six digits: only the score's last bits
differ, and the hash still catches it on the tick it happened. The rollback
log and the lockstep log are the same file, byte for byte. The last line of
every run is a machine-readable `EKIT-LOCKSTEP v1 result=PASS|FAIL ...`
summary; the exit status is 0 when the mode's claim held.

CI (`lockstep` jobs in `.github/workflows/ci.yml`) runs all three modes on
Linux and Windows (and macOS when a runner is available), uploads each OS's
hash log, and a final job checks that every log is identical.

## From C++: 5,000 units, two peers

`crates/ekit-ffi/examples/cpp/lockstep.cpp` is the same idea for a C++
engine: C++17, the standard library and `ekt_core.h` only (no
experimental call). Two peers in one process step the same 5,000-unit
battle (eight players, two teams, integer positions and hit points, a
uniform grid for the four nearest enemies) from the same command words.
The rows go to `ekt_think` as Q16.16 integers (`EKT_INPUT_Q16_16`), with a
life table, and each tick's digest is the game's own state (FNV-1a over
every unit) chained through `ekt_decisions_hash` and `ekt_life_hash`.

```sh
cargo build --release -p ekit-ffi
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
    crates/ekit-ffi/examples/cpp/lockstep.cpp target/release/libekt.a \
    -lpthread -ldl -lm -o target/ekt_lockstep_cpp
./target/ekt_lockstep_cpp                  # clean: both digests identical
./target/ekt_lockstep_cpp --inject 120     # peer B: one bit of player 0's command flipped at tick 120
```

The file header has the clang, MSVC and MinGW lines. `--inject T` flips
one bit (`--bit B`, default 30, the stance bit; `--bit 0` moves a rally
point by 1 cm) of one player's command for tick `T` on peer B only, and
the program stops at the first tick whose digests differ and names the
first differing unit with both peers' state and decision:

```text
DESYNC at tick 120: peer A digest 7fcd34e24962bf03, peer B digest 06285231bc224728
  first differing unit: 0 (player 0, team 0); 625 of 5000 units differ
    peer A: pos (4138, 8539) hp 100 ammo 10; decided advance target -1 score 0.999858 (bits 0x3f7ff6ba)
    peer B: pos (4138, 8539) hp 100 ammo 10; decided advance target -1 score 0.999948 (bits 0x3f7ffc98)
ok: the one-bit input difference at tick 120 was found at tick 120
```

It prints the time per tick it measured. One run on an Intel Core
i7-9750H laptop (6 cores, Windows, MinGW g++ 16 against the release DLL,
about 15 % background load), 200 ticks: `ekt_think` for 5,000 rows median
1.8 ms, p99 3.5 to 4.6 ms; the whole step of one peer (the sample's own
grid search, rows and movement included) median 6.0 to 6.4 ms. Those are
one machine's numbers under its load at the time: run it on yours. CI
runs it on Linux against the debug library, where it is several times
slower; CI checks the digests, not the time.

## The AI state hash

```c
uint64_t h;
ekt_decisions_hash(live, n, tick, &h);  /* this tick's decisions */
ekt_life_hash(life, h, &h);             /* + goals, plans, memory (if you use life) */
ekt_memory_hash(memory, h, &h);         /* + perception memory (experimental) */
```

Rust: `ekit_core::decisions_hash(&decisions, tick)`,
`LifeTable::state_hash(seed)` and `MemoryTable::state_hash(seed)`.

- **What it covers.** Every field of every decision row (`verb_id`,
  `action_id`, `target_id`, `waypoint_id`, the score by its exact bits), in
  row order. The life hash covers everything in the resident table that later
  decisions depend on: goal and its target, plan and step, progress, pulses on
  the goal, deadline, the interrupt flag, the goal saved by an interrupt, and
  the event memory oldest first.
- **Strength.** 64 bits. Changing any single row always changes the hash;
  two different ticks collide with probability about 2^-64.
- **Cost.** Pure integer arithmetic, no allocation: about 1 ns per decision
  row (measured 1.0 ns on a loaded 2-core cloud VM; the demo prints its own
  measurement), and 5 to 20 ns per life resident. 200 units cost a few
  microseconds per tick.
- **Stable.** The algorithm is EKIT-AIHASH v1 and never changes. It is
  defined on field values, not on memory, so it is the same on little- and
  big-endian machines and in every float mode. If you need it outside Fatelock
  (a server written in another language, a replay tool), here it is in full:

```text
M = 0x9e3779b97f4a7c15
K = [0x243f6a8885a308d3, 0x13198a2e03707344, 0xa4093822299f31d0, 0x082efa98ec4e6c89]

u    = the rows' fields as u32s, five per row in field order:
       verb_id, action_id, target_id, waypoint_id, bits(score)
w[j] = u[2j] | u[2j+1] << 32          (odd count: the last high half is 0)
       (= the EktDecision array, 20 bytes a row, read as little-endian u64s)

lane[k] = seed ^ K[k]                 k = 0..3
for j in 0..len(w):  lane[j % 4] = rotl64(lane[j % 4] ^ w[j], 29) * M     (mod 2^64)
h    = lane[0] ^ rotl64(lane[1], 16) ^ rotl64(lane[2], 32) ^ rotl64(lane[3], 48) ^ rows
hash = fmix64(h)      (h ^= h >> 33; h *= 0xff51afd7ed558ccd; h ^= h >> 33;
                       h *= 0xc4ceb9fe1a85ec53; h ^= h >> 33)
```

The life hash feeds the same lanes, resident by resident, with 17 `u64`
words each (`a | b << 32` packs two `u32`s, floats by their bits), and
`rows` = the number of residents:

```text
goal | goal_target << 32,  plan[0] | plan[1] << 32,  plan[2] | plan[3] << 32,
plan[4] | plan[5] << 32,   plan[6] | plan[7] << 32,  plan_step | progress << 32,
pulses_on_goal | interrupted << 32,  deadline_pulse,
saved goal | saved target << 32,  saved step | saved progress << 32,
saved pulses,  saved pulses left,  memory_len,
memory[0] | memory[1] << 32, ..., memory[6] | memory[7] << 32     (oldest first, EKT_NO_ID past memory_len)
```

A resident with planner state (non-zero facts, plan facts or plan status:
a brain with `facts = ...` and `ekt_life_set_facts`) adds three more words
right after its 17: `facts`, `plan_facts`, `plan_status`
(`EktLifePlanInfo`). A table that never saw the planner hashes exactly as
before, so every test vector below still holds.

Test vectors (from `crates/ekit-core/src/statehash.rs`, which an
independent implementation of the text above reproduced): no rows, seed 0:
`0x5d387212dd445ee0`; a fresh 3-resident life table, seed 0:
`0xaace172ec0bed2d0`.

The perception memory hash (`ekt_memory_hash`) feeds the same lanes, row by
row, with 93 `u64` words each: the row's 186 32-bit values packed two to a
word (`a | b << 32`, floats by their bits, signed cells as two's complement),
and `rows` = the number of rows. A row's values, in order:

```text
pulses, suspicion, has_last_known, last_target_id, last_kind,
last_known x y z, last_age, pos x y z, the 10 outputs (EKT_PERCEPTION_* order),
stimulus cursor, stimulus count,
8 stimuli: kind, source_id, pos x y z, strength, age_pulses, 0,
searched count, 16 searched spots: cell x y z, weight,
known count, 8 known targets: target_id, familiarity, threat, age_pulses
```

Ring slots past their count hold their cleared value (0, and `EKT_NO_ID` for
a known target's id). Test vector (`crates/ekit-core/src/perception.rs`): a
fresh 3-row table with the default config, seed 0: `0xb5804fb9a3c5457b`.

## Lockstep: what the game must do

1. **Same inputs to Fatelock on every peer.** Fatelock guarantees same output for
   same input; the observation rows and candidates are the game's. Build
   them only from simulated state and confirmed inputs, never from render
   state, wall-clock time, frame rate, local camera or anything only one
   peer has. Float math on the game side must itself be deterministic: no
   fast-math, the same operation order everywhere, no `x87` builds. The
   demo keeps positions in integers and computes each feature with one
   correctly rounded operation (`sqrt`, `/`), which is the same everywhere.
2. **Same order.** Fill rows in a fixed order (unit id, not a hash map's
   iteration order). Pick the nominated targets with a deterministic
   tie-break (the demo sorts by `(distance, unit id)`).
3. **Same calls.** The same brain and adapter files (compare a hash of
   each file in the lobby; `ekt_brain_version` is experimental), the same
   per-tick call sequence, `pulse` = the simulation tick. Swap brains only at a tick all
   peers agreed on.
4. **Hash after the decision call, every tick.** Hash the live decision
   buffer after `ekt_think` (after the last `ekt_think_range` of the tick
   when you split it, and after `ekt_decisions_apply` if you use it), then
   the life table. Seed with the
   tick number so a mismatch names the tick, and send the hash in the next
   input message. Hashing your own game state too is good practice; the AI
   hash then tells you whether the AI or the rest of the game diverged
   first.
5. **On a mismatch, dump.** The tick's decisions (and `ekt_life_info` of the
   residents) from both peers name the first differing NPC; the demo's
   `--perturb` output is that report. Record the match with `ekt_replay_*`
   and the developer can re-decide the exact rows offline.

**Bounding a frame.** Decide a fixed number of rows per frame with a
cursor of your own over `ekt_think_range` ([integration.md, "Bounding a
frame"](integration.md#bounding-a-frame-10-core)): which NPC is decided on
which frame then depends only on the frame number, the same on every peer.
The cursor is game state: send it nowhere, but save it with each rollback
frame.

**Crowds and budgets (experimental).** A crowd decides a fixed number of rows per frame by
default (`ekt_crowd_set_fixed_rows` changes it), regardless of time. Do not
opt in to the wall-clock budget (`ekt_crowd_set_fixed_rows(crowd, 0)`) in a
lockstep game: it adapts its row cap to the time each frame took, and time
differs between machines (such frames report `wall_clock = 1`).

**GPU path.** The GPU computes the layers in floating point that is not
bit-identical across GPUs ([GPU thinker](integration.md#gpu-thinker)). Use
the CPU thinker for anything inside the lockstep simulation; the GPU path is
for crowds that only one machine simulates.

## Threading

- One thinker per simulation thread; a `EktBrain` / `EktAdapter` is
  read-only once loaded and may be shared.
- `ekt_thinker_create(..., threads, ...)` splits large batches (512 rows and
  up) over worker threads. The decisions are bit for bit what one thread
  gives (`tests/thinker_threads.rs`), so the thread count may differ between
  peers.
- A call with a life table or any `ekt_think` option runs on the calling
  thread; split it yourself with `ekt_think_range`, one thinker per worker
  (a life batch is not split: it is one call).
- **Each worker's thinker checks its own ticks.** A range call accepts the
  tick of that thinker's last call, so one tick's ranges may share a
  thinker, and every thinker must see the tick advance from one tick to
  the next. After a loaded save or a new match, set `EKT_THINK_RESET_TICK`
  on each worker thinker's first call, not only the first worker's. In a
  rollback, restore each worker's thinker too: `ekt_snapshot(worker,
  NULL, NULL, ...)` holds only its last tick (48 bytes,
  `spec/snapshot-v1.md`), or set `EKT_THINK_RESET_TICK` on each worker's
  first call after the rollback.
- The hash functions are pure; call them from any thread.

## Float modes (flush-to-zero, rounding)

Game engines often switch a thread to flush-to-zero / denormals-are-zero
(x86 MXCSR FTZ/DAZ, Arm FPCR FZ) for speed. Those modes belong to the
thread, so a peer whose sim thread flushes subnormals could decide a row
differently from one that does not wherever a value is subnormal. On
x86_64, 32-bit x86 and AArch64 every decision call sets the IEEE defaults
for its own duration, masks every float exception, and restores the host's
control word and exception flags afterwards (`ekit_core::fpenv`), so the
host's float modes no longer matter and a host that traps on float
exceptions is not interrupted by the engine's maths. Elsewhere, or on an older build,
call Fatelock from a thread with the default float modes, or the same modes on
every peer. The desync-check kit's FTZ probe
([desync-check.md](desync-check.md)) tells you which kind of build you
have. The hash itself is integer-only and unaffected either way.

## Rollback: what to snapshot

Rollback netcode predicts remote inputs, and when the real input arrives and
differs, restores the state of that tick and re-simulates to the present.
For the AI to re-decide exactly, the snapshot must hold everything a
decision depends on:

| state | snapshot it? | how |
|---|---|---|
| your game state (positions, health, ...) | yes | your own copy |
| the verb clock you send in candidates (`last_verb_id`, `prev_verb_id`, `verb_age_pulses`) | yes | it is game state |
| the NPCs' modes (`mode_id`, `mode_age_pulses`) | yes, for a brain with modes | they are game state: the row fields you send back from `out_modes` |
| the live decision buffer | yes | `memcpy` of the `EktDecision` array: it is in/out, a row that fails or has no legal verb keeps last tick's decision |
| the thinker's last checked tick | yes | `ekt_snapshot(thinker, life, NULL, buf, len, &n)` into the frame, `ekt_restore` from it; one buffer holds the thinker's tick and the resident table. Nothing else carries over between calls |
| the resident table (goals, plans, memory) | yes, if you use life | in the same `ekt_snapshot` buffer (the experimental `ekt_life_copy` copies a table into a spare `EktLife` instead) |
| your frame cursor ("Bounding a frame") | yes, if you slice frames | it is game state |
| an experimental crowd cursor (`EktCrowd`) | yes, if you use one | fixed rows: its position, restored with `ekt_crowd_seek` |
| brain and adapter | no | read-only; just re-simulate with the brain that was live at that tick |

**The AI state in your frame.** Keep the snapshot in the game's own saved
frame and make every step

```text
ekt_restore(from the previous frame)  ->  ekt_think  ->  ekt_snapshot(into this frame)
```

so a rollback is not a special case: re-run the steps from an older frame.
The restore puts back the thinker's last tick with the resident table,
which is why the older tick is accepted without `EKT_THINK_RESET_TICK`.
`crates/ekit-ffi/examples/c/core_rollback.c` does this with `ekt_core.h`
alone (16 NPCs with a life table, rolled back 7 ticks: the same hashes;
again with a late input: that tick's hash differs).

Size each frame's AI buffer once, at match start (`ekt_snapshot` with
`buf` NULL reports the bytes), so a snapshot is a copy into memory you
own, never an allocation. The demo keeps `max latency + 2` snapshots in a ring
(`Snapshot` in `examples/lockstep/main.rs`), and the hash it records for a
re-simulated tick replaces the predicted one; once every input of a tick is
confirmed, that tick's hash and every decision row equal the plain run's.

Re-simulation re-runs the decision call for each replayed tick, so its cost
is the decision cost times the rollback depth; size the window (or decide a
subset of NPCs per replayed tick with a fixed-rows crowd) accordingly.
