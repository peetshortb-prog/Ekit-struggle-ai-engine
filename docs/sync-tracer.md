# Sync tracer: find any desync, not just AI ones

Most lockstep desyncs come from the game's own simulation, not its AI: a
hash map iterated in another order, an uninitialised field, a physics step
that read positions already moved this tick, a float printed and re-parsed.
Ekit's decision engine is bit-identical on every machine, but
`ekit-check --first-divergence` on replay files only sees what passes
through it. The sync tracer sees **any game state**: the game records what
it wants checked (positions, RNG state, entity counts, health, physics
contacts), once per tick, and two machines' logs are compared down to the
tick, the channel, the entity and the byte.

It does not need Ekit brains or thinkers. A studio can adopt it with its own
AI; when it does use Ekit, the AI's decisions go on a channel of the same
log, so AI and game state share one timeline.

**What it finds.** The first tick where two machines differ, the channel,
the record, the entity, the field and both values, and a plain verdict on
whose fault it is:

```text
DESYNC at tick 43 on 'ball' (channel 2): value
VERDICT: not the AI: game state channel 'ball' differs first, field 'vy' (A -0.21941446 (0xbe60ae2f), B -0.21941447 (0xbe60ae30))
  (channel 'ball' holds no Ekit decision records, so it is taken for game state)
```

or `the AI: decision channel 'ai' differs first, entity 7, field 'action'`
followed by `everything recorded before it agrees`. Which channels are game
state and which are the AI is read from their records
([The verdict](#the-verdict)); traces from GGRS, Tickwise or Photon Quantum
come in through a text interchange ([Imports](#imports)).

- Rust: the `ekit-sync` crate (`crates/ekit-sync`), `no_std` + `alloc`, no
  dependencies.
- Command line: `ekit-sync diff a.ekitsync b.ekitsync` (and `import`,
  `text`) from the same crate, with nothing else: `cargo run -p ekit-sync
  --bin ekit-sync -- diff a.ekitsync b.ekitsync`.
- C: `ekt_sync_*` in `ekt.h`, in the same `libekt` as the rest of the
  engine (one library and one header for the Unity, Godot and Unreal
  plugins; the CPU-only build `--no-default-features` is small).
- Comparing two files today: `ekt_sync_first_divergence` (C) or
  `ekit_sync::first_divergence` (Rust), which return and print the report;
  the two demos below call them.
- In the Workbench: `ekit-check --first-divergence a.ekitsync b.ekitsync`
  prints the same report from the two files, and
  `ekit-view --sync a.ekitsync [b.ekitsync]` draws a lane per channel and
  marks where two files part. They come with the Workbench's sync-tracer
  pull request ("Find any desync, not just AI ones"), the build the
  round-3 buyers used; a Workbench built from before it answers `bad
  magic` to an `.ekitsync` file.

## In a game loop

```c
EktSyncLog *log;
ekt_sync_open(8u << 20, 600, 0, &log);          /* 8 MiB, ring of the last 600 ticks */
ekt_sync_name_channel(log, 1, "positions");
ekt_sync_name_channel(log, 2, "rng");
ekt_sync_name_channel(log, 3, "ai");

/* every tick, after the simulation step */
ekt_sync_begin_tick(log, tick);
for (i = 0; i < unit_count; ++i)                  /* in id order, never in hash-map order */
    ekt_sync_record_f32s(log, 1, units[i].id, units[i].pos, 3);
ekt_sync_record_u64(log, 2, EKT_SYNC_NO_ENTITY, rng_state);
ekt_sync_record_decisions(log, 3, decisions, rows, npc_ids, 0);  /* optional: Ekit's AI */
uint64_t h;
ekt_sync_end_tick(log, &h);                       /* send h with the tick's inputs */

/* a peer's h differs: */
ekt_sync_write_file(log, "desync-tick-1234.ekitsync");
```

Then, with both peers' files, call `ekt_sync_first_divergence` (or
`ekit_sync::first_divergence`) on their bytes and print the report it
fills, as the two demos below do. With the Workbench the same comparison
is one command, and this repository's `ekit-sync` tool gives the same report
with its verdict:

```text
ekit-check --first-divergence host.ekitsync client.ekitsync   # the Workbench
ekit-sync diff host.ekitsync client.ekitsync                   # this repo, no engine needed
```

The verdict line is in the text report (`Divergence::to_text`,
`ekit-sync diff`); the C struct `EktSyncDivergence` is unchanged and does
not carry it.

The demos do exactly this:

- `cargo run -p ekit-sync --example two_machines [out-dir]` (Rust): an RTS
  where machine B updates workers by iterating a `HashMap`. The tracer
  finds tick 27, channel `gold`, entity 9 (`A: 1`, `B: 0`: the other worker
  got the contested gold), and that `positions` diverge one tick later.
- `crates/ekit-ffi/examples/c/sync_two_machines.c` (C99, only `libekt`):
  sixteen soldiers push apart when they crowd; machine B applies the push
  in its entity hash table's bucket order, and an Ekit CPU thinker decides
  for every soldier from how crowded it is. The tick hashes first split at
  tick 33; the per-channel hashes say `positions` and `ai`; the file
  comparison names record 2 (entity 2), byte 0 (x): `A 3.26714993
  (0x405118fc)`, `B 3.27955961 (0x4051e44e)`. The AI diverges because the
  game state did, not before.
- `cargo run -p ekit-sync --example ggrs_adapter [out-dir]`: a GGRS-style
  rollback session ([GGRS](#ggrs-and-bevy_ggrs)); GGRS reports the desync at
  its next check (frame 50), the tracer names frame 43, `ball`, field `vy`:
  not the AI.

## The verdict

The report says plainly where the first difference is. A channel's role is
read from what it holds, in either file:

| the channel holds | it is taken for | a first divergence here reads |
|---|---|---|
| Ekit decision or AI-hash records (`ekt_sync_record_decisions`) | the AI | `the AI: decision channel 'ai' differs first, entity 7, field 'action'` |
| any other records (positions, RNG, inputs, `players[2].pos`) | game state | `not the AI: game state channel 'physics' differs first` |
| no records in either file (hash-only mode, or they did not fit) | unknown | `unknown: channel 'physics' differs first, but neither file holds records for it` |

The line after the verdict says why the channel was taken for what it is
(`it holds no Ekit decision records`). Inputs are game state here: when the
machines were fed different inputs, the verdict is `not the AI` on the
input channel.

The verdict is about **order**: the report takes the channel whose first
differing record the game recorded earliest (the game records in
simulation order), so when game state and AI both differ in a tick, the one
recorded first is blamed, and the other is listed with its role (`also
differing this tick: 'ai' (channel 4, AI)`). Record inputs first, then the
simulation, then the AI's decisions, or in whatever order your tick really
runs. `the AI` is followed by `everything recorded before it agrees (game
state)` only when a game state channel has records in both files at a
common tick at or before the divergent one, and both files keep that
tick's records. Otherwise (no game state channel, game state only in later
ticks, or a hash-only or dropped tick) it reads `VERDICT: the AI channel
'ai' differs first, ..., but no game state was recorded in both files at or
before this tick, so the cause may be upstream`. In hash-only files the
order within a tick is not known: the lowest channel id is reported and a
note says so.

**Field names.** A decision row always names its field (`verb`, `action`,
`target`, `waypoint`, `score`). Other channels get field names from a text
import ([Imports](#imports)): `channel 1 physics x,y,vx,vy` makes element 3
of a record `vy`, and the report says `field 'vy'` with both values. Names
live in memory only: a `.ekitsync` file stays version 1 and does not store
them, so `ekit-sync import` drops them (and says so). To see them in a report, compare
the text files themselves (`ekit-sync diff a.txt b.txt`); a Rust tool can
also fill `SyncFile::field_names` before comparing, as the GGRS example
does.

## Modes

| | stores | a file names | cost (one 2.8 GHz Xeon core, 10,000 entities x 2 records a tick) |
|---|---|---|---|
| full bytes (default) | hashes and every record | tick, channel, record, entity, byte, both values | 1.6 ms a tick (81 ns a record) |
| `EKT_SYNC_HASH_ONLY` | hashes only (32 bytes a tick + 16 a channel) | tick and channel | 0.67 ms a tick (34 ns a record) |

`ring_ticks` N > 0 keeps the last N ticks (the oldest go first; fewer when
`capacity_bytes` fills first): leave it on, and write the ring when a peer
reports a mismatch, or from a crash handler (`ekt_sync_write` into a
preallocated buffer allocates nothing). `ring_ticks` 0 keeps the first ticks
until the storage is full, then keeps hashing without storing (a bounded
debugging session). A tick whose records alone do not fit keeps its hashes
(`TICK_RECORDS_DROPPED`): the file still names its channel.

`EKT_SYNC_CANONICAL_NAN` hashes and stores every NaN of a typed float record
as the canonical NaN (`0x7fc00000` / `0x7ff8000000000000`), so NaN payloads
(x86 and ARM make different ones) do not count. `-0.0` and `0.0` always
differ.

After `ekt_sync_open` nothing allocates: begin, every record, end, channel
hash, stats, and `ekt_sync_write` run in the memory allocated at open
(`crates/ekit-sync/tests/sync_alloc.rs` and
`crates/ekit-ffi/tests/sync_alloc.rs` count every allocation).

## The C API

| function | what |
|---|---|
| `ekt_sync_open(capacity_bytes, ring_ticks, flags, &log)` / `ekt_sync_close(log)` | open (all storage allocated here; 256 bytes to 1 GiB, `EKT_STATUS_CAPACITY_EXCEEDED` above) / close |
| `ekt_sync_name_channel(log, id, "positions")` | name a channel for reports (1 to 63 UTF-8 bytes; no hash changes) |
| `ekt_sync_begin_tick(log, tick)` | ticks must increase (rollback games record confirmed ticks) |
| `ekt_sync_record(log, channel, entity, bytes, len)` | raw bytes, hashed as given |
| `ekt_sync_record_u32 / _u64 / _f32 / _f64(log, channel, entity, value)` | one typed value |
| `ekt_sync_record_u32s / _u64s / _i32s / _i64s / _f32s / _f64s(log, channel, entity, values, count)` | an array as one record (a position, a state row) |
| `ekt_sync_record_decisions(log, channel, decisions, rows, entity_ids, flags)` | Ekit decisions: one record per row, or with `EKT_SYNC_DECISIONS_AIHASH` one `ekt_decisions_hash` (seeded with the tick) |
| `ekt_sync_end_tick(log, &hash)` | the tick hash, to exchange every tick |
| `ekt_sync_channel_hash(log, channel, &hash, &count)` | a channel's hash in the last ended tick: narrow a mismatch without a file |
| `ekt_sync_stats(log, &stats)` / `ekt_sync_clear(log)` | counters (`EktSyncStats`) / forget every tick |
| `ekt_sync_write(log, buf, len, &out_len)` / `ekt_sync_write_file(log, path)` | the `.ekitsync` file (`buf` NULL asks the size) |
| `ekt_sync_first_divergence(a, a_len, b, b_len, &d)` | compare two files in-process (`EktSyncDivergence`) |

`entity_id` is the game's own 64-bit id; `EKT_SYNC_NO_ENTITY` for values
that belong to no entity. Channel ids are the game's own (up to 256
channels a log). Every function returns an `EktStatus` and follows the
conventions at the top of `ekt.h` (handles not synchronised: one thread per
log).

## Recording well

- **Record in a canonical order** (sorted by entity id), never in the order
  of a hash map, a set, or anything keyed by pointers. The tracer compares
  records in the order they were recorded, so recording in container order
  reports a desync that is only in the log. When two sides recorded the
  same entities in another order, the report says so.
- **Zero struct padding**, or record fields with the typed functions: a raw
  `ekt_sync_record` of a struct hashes its padding bytes, which are
  whatever was in memory (a real uninitialised-value bug, or a false one).
- **One channel per kind of state** (positions, velocities, health, RNG,
  entity count): the session summary then says which kind of state diverged
  first, and the first divergent tick usually names the cause, while later
  ticks show what it spread to.
- **Rollback**: record confirmed ticks only (tick numbers must increase).

## The hash: EKIT-SYNCHASH v1

Fixed forever (a change would be v2 under a new name), defined on
little-endian bytes so every machine and any language computes the same
value. FNV-1a 64:

```text
fnv(h, byte) = (h ^ byte) * 0x00000100000001b3      (wrapping u64)
start        = 0xcbf29ce484222325

channel hash of a tick, from `start`, for each record of the channel in the
order recorded:
    entity (u64 LE), kind (u16 LE), len (u32 LE), the len data bytes
tick hash, from `start`:
    tick (u64 LE); then for each channel with at least one record this
    tick, by ascending channel id:
        channel id (u32 LE), record count (u32 LE), channel hash (u64 LE)
```

Typed records store their elements little-endian whatever the CPU, floats
by their bits. Kinds: 0 bytes, 1 u32, 2 u64, 3 i32, 4 i64, 5 f32, 6 f64,
7 decision (verb, action, target, waypoint as u32, score as f32 bits:
20 bytes), 8 AI hash (one EKIT-AIHASH v1, u64). The order of channels within
a tick does not change the tick hash; the order of records within a channel
does. `tests/sync.rs::tick_hash_is_the_documented_one_and_never_changes`
recomputes the hash from this text and pins one value.

## The `.ekitsync` file, version 1

The normative description, with every check a reader makes, is
[`spec/sync-v1.md`](../spec/sync-v1.md); this section is its summary.

Its own container with its own magic, unrelated to the `.ekreplay` replay
format (which this does not change). Every integer is little-endian; there
is no padding. A reader refuses another magic, another version, a bad
checksum, and any tick or channel hash that does not match what the file
holds.

```text
file header, 48 bytes
  0  magic            8   "EKITSYNC"
  8  version          u32 1
 12  flags            u32 EKT_SYNC_HASH_ONLY (1) | EKT_SYNC_CANONICAL_NAN (2)
 16  ring_ticks       u32 the log's ring (0: kept from the start)
 20  channel_count    u32
 24  tick_count       u32
 28  reserved         u32 0
 32  ticks_dropped    u64 ticks begun but not in the file (ring evictions, a full log)
 40  ticks_truncated  u64 ticks whose records did not fit (session total)
channel table, channel_count entries, by ascending id
  id u32, name_len u32 (0: unnamed), name (name_len UTF-8 bytes)
ticks, tick_count blocks, by ascending tick
  tick header, 32 bytes
    0  tick           u64
    8  hash           u64 the tick hash
   16  flags          u32 TICK_RECORDS_DROPPED (1)
   20  summary_count  u32 channels with records this tick
   24  record_count   u32 records stored below (0 in hash-only mode)
   28  records_bytes  u32 bytes of the records below
  records, record_count entries, in the order recorded
    channel u32, kind u16, reserved u16 (0), entity u64, len u32, data (len bytes)
  channel summaries, summary_count entries, by ascending channel id
    channel u32, count u32 (records this tick), hash u64
trailer
  checksum u64        FNV-1a 64 (start 0xcbf29ce484222325) of every byte before it
```

A tick block is laid out in memory exactly as in the file (header, records,
summaries), so writing the ring is one copy. A record of a tick still open
is not in the file.

## Comparing

`ekt_sync_first_divergence` (C) and `ekit_sync::first_divergence` (Rust),
and the Workbench's `ekit-check --first-divergence`, match ticks by number (two rings of
different sizes still line up), and take apart the first common tick whose
hash differs:

1. the channels whose summaries differ there (the report picks the one
   whose first differing record came earliest in A's record order: the game
   records in simulation order, so that is the first thing that went wrong;
   without records, the lowest id);
2. the verdict ([The verdict](#the-verdict)), in the text report;
3. the first record that differs on it: another entity, kind, length, or
   value, with the first differing byte, its element (and field name, when
   known), both values decoded, and both elements' bits;
4. a session summary: every channel that ever differs, by the first tick it
   differs at, its role, and in how many common ticks.

`ekit-check` and `ekit-sync diff` exit 0 when
the files agree, 1 when they diverge (or share no tick), 2 for a bad file,
like the replay comparison.

## Imports

Fatelock compares traces from other tools through **EKIT-SYNC-TEXT 1**, a
line-based text form of a `.ekitsync` file that any language can write
(the spec is in `crates/ekit-sync/src/text.rs`; `SyncFile::from_text` /
`to_text` in Rust). The first line is the header `ekit-sync-text 1`; case
does not matter (`EKIT-SYNC-TEXT 1` reads the same), and Fatelock writes it
in lower case. A trace with records, `peer_a.txt`:

```text
ekit-sync-text 1
# comments and blank lines are ignored
channel 1 physics x,y,vx,vy
channel * inputs
tick 120
r inputs - bytes 0a01
r physics 100 f32 1.5 2 0.5 -0.25
tick 121
r inputs - bytes 0a01
r physics 100 f32 1.5 2 0.5 -0.5
```

and one with checksums only (`flags 1`, hash-only: `sum` lines instead of
`r` lines):

```text
ekit-sync-text 1
flags 1
channel * physics.system
tick 120
sum physics.system 1 0x9e3779b97f4a7c15
tick 121
sum physics.system 1 0x2545f4914f6cdd1d
```

The lines:

- `flags <n>`, optional, before the first tick: 1 hash-only, 2 canonical
  NaN (every f32, f64 and decision-score NaN is stored and hashed as the
  canonical NaN, as a log with `EKT_SYNC_CANONICAL_NAN` does).
- `channel <id|*> <name|-> [fields]` declares a channel before use; `*`
  derives the id from the name, so two machines' exports line up.
- `tick <n> [dropped]`, in ascending order.
- `r <channel> <entity|-> <kind> <values...>`: one record, in recording
  order; `<channel>` is the id or the name.
- `sum <channel> <count> <hash>`: a channel's summary instead of its
  records (a hash-only file, or a `dropped` tick). A tick has `r` lines or
  `sum` lines, not both.

There is no role column: roles are read from the records
([The verdict](#the-verdict)). A name is 1 to 63 bytes with no whitespace,
not `-` (that means unnamed) and not a number (decimal or `0x` hex, which
`r` and `sum` lines would read as an id); at most 256 channels, as in a
log. `ekit-sync text` writes a log's channel name that breaks these rules
as `-` (unnamed): ticks, records and hashes still round-trip, that name
does not. Numbers are ASCII digits (a leading `-` only for `i32` and
`i64`) or `0x` and hex digits, never `+`. Kinds and values: `u32 u64 i32
i64` (decimal or `0x` hex), `f32 f64` (decimal as Rust prints it, `inf`,
`nan`, or `0x` bits, which a NaN must use to keep its payload), `bytes`
(hex), `decision` (verb action target waypoint score a row, `-` for none),
`aihash` (one u64). Hashes are computed on import exactly as a log
computes them, so an import is a real version 1 `.ekitsync` file (without
the field names). Files are UTF-8 (a byte order mark is skipped); UTF-16,
which Windows PowerShell 5.1's `>` writes, is refused with a message.

```text
ekit-sync import peer_b.txt peer_b.ekitsync     # text -> new file (field names dropped)
ekit-sync diff peer_a.txt peer_b.ekitsync       # either form, either side
ekit-sync diff peer_a.txt peer_b.txt            # text on both sides keeps field names
ekit-sync text peer_b.ekitsync                  # any trace as text, to read or edit
```

`import` never overwrites: it refuses (exit 2) when the output file
already exists.

### Tickwise `.rec`

Tickwise 0.2.0 documents its `.rec` container only in outline (magic
`TKWS`, trailer magic `TKWE`, a 28-byte trailer of tick count, index offset
and checksum, then skippable chunks, little-endian, "may break freely until
1.0"), not the byte encoding of each chunk, so Fatelock does not read `.rec`
bytes: guessing would break silently on their next release. Instead, a
short exporter on the Tickwise side turns its decoded chunks into
EKIT-SYNC-TEXT, through Tickwise's own reader (`RecReader` and its `Chunk`
values):

| Tickwise chunk | EKIT-SYNC-TEXT |
|---|---|
| `InputFrame { tick, data }` | `channel * tickwise.input`; `r tickwise.input - bytes <hex>` every tick (a frame holds until the next one) |
| `LightHashBatch { first_tick, hashes }`, `FullHash { tick, hash }` | `channel * tickwise.light_hash` (or `.full_hash`); `r ... - u64 <hash>` |
| `StateDump { tick, dump }` | one channel per dump path, `channel * players[2].velocity.x`, one record a tick |
| `Snapshot`, `Marker`, `Unknown` | skipped |

Dump values: `Bool` → `u32` 0/1, `I64` → `i64`, `U64` and `Len` → `u64`,
`F32` → `f32`, `F64` → `f64`, `Str` → `bytes` (UTF-8), `Bytes` → `bytes`,
`Null` → `bytes` with no value. Declare the paths with `*` ids so both
peers' exports line up, and write the ticks in order. The report then names
the dump path as the channel: `not the AI: game state channel
'players[2].velocity.x' differs first`, or `'tickwise.input'` when the
inputs differ (`tests/host_state.rs` has the shape). Where Tickwise stops
at the field, the same trace can carry the game's Ekit decisions on an `ai`
channel.

### GGRS and bevy_ggrs

GGRS checks a `u128` checksum per saved frame every `interval` frames and
raises `GgrsEvent::DesyncDetected { frame, local_checksum, remote_checksum,
addr }`; that says the peers split somewhere in the last interval.
`crates/ekit-sync/examples/ggrs_adapter.rs` (no dependency: the GGRS types
it needs are mirrored) shows the adapter:

1. Open a ring (`ring_ticks` 600) and name the channels: the checksum
   (`ggrs.checksum`), the game's state channels, the AI's decisions.
2. Where the game handles `GgrsRequest::SaveGameState { cell, frame }`
   (bevy_ggrs: in the rollback schedule, after the simulation systems),
   stage that frame's records keyed by frame; a resimulated frame replaces
   its staged copy.
3. After each `advance_frame`, write staged frames up to
   `session.confirmed_frame()` to the log, in order: the tracer then holds
   each confirmed frame once.
4. On `DesyncDetected` (`session.events()`), write the ring and send it to
   the peer, or collect both from a test harness, and run `ekit-sync diff`.

Record the checksum last in each frame: it only summarises the state, so
the channels recorded before it name the cause. In the example GGRS
reports frame 50; the tracer names frame 43, channel `ball`, field `vy`
(the example adds the field names in memory before comparing).

### Photon Quantum

Quantum detects checksum mismatches itself and can dump the frame on a
mismatch (`ChecksumErrorFrameDump`, `CallbackChecksumError`), but the dump's
text layout is not a published format, so Fatelock does not parse it.
Export into the channel format instead:

- per system, or per component type you suspect, compute a 64-bit checksum
  (Quantum's own frame checksum, or a hash of the components in entity
  order) every verified frame, and write one line per system:
  `r physics.system - u64 <checksum>` after `channel * physics.system` (one
  channel a system, in the order the systems run);
- for small state worth reading (a few components of a few entities),
  write the values: `channel * Transform2D[e12] x,y,rot` and `r
  Transform2D[e12] 12 f32 <x> <y> <rot>` (FP values as their raw `i64`
  with kind `i64`, or converted to `f64`);
- inputs: `channel * inputs` and the player inputs of the frame as `bytes`;
- keep the last few hundred verified frames in a ring of text lines and
  write them when the checksum-error callback fires, on both clients.

`ekit-sync diff` then names the first frame and the first system that
differs, in the order the systems ran, or the inputs channel.

## Tests

- `crates/ekit-sync/tests/host_state.rs`: a game state divergence named at
  its tick as not the AI, the AI's still attributed to the NPC, inputs,
  mixed cases by order, hash-only files as unknown, an AI-only trace that
  does not claim the game state agrees, `to_vec` byte for byte what the log
  wrote, text round trips (every kind, NaN payloads, hash-only, field
  names), Tickwise-shaped and hand-written imports (a version 1 file
  without field names), bad text named by line.
- `crates/ekit-sync/tests/cli.rs`: `ekit-sync import`, `diff`, `text`, exit
  codes.
- `crates/ekit-sync/tests/sync.rs`: the hash against an independent
  implementation of the text above, the pinned value, round trips, the ring
  (with wraparound), a full log, a tick too big for storage, hash-only
  mode, canonical NaN, every error, every kind of divergence, damaged files.
- `crates/ekit-sync/tests/sync_alloc.rs`, `crates/ekit-ffi/tests/sync_alloc.rs`:
  zero allocations per tick (full, ring, hash-only; Rust and C ABI).
- `crates/ekit-ffi/tests/sync.rs`: the C ABI hashes like the crate, files,
  `ekt_sync_first_divergence`, decisions on a channel (per row and
  `ekt_decisions_hash`), error codes and messages.
- `fuzz/fuzz_targets/sync_file.rs`: `SyncFile::parse` on untrusted bytes.
- CI runs both demos on Linux x86_64, CPU-only and Linux ARM64 (the GGRS
  adapter on Linux x86_64 only, next to the Rust demo), and the
  crate's tests under wasmtime (`wasm32-wasip1`).
