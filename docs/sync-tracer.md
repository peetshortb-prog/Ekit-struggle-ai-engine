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

- Rust: the `ekit-sync` crate (`crates/ekit-sync`), `no_std` + `alloc`, no
  dependencies.
- C: `ekt_sync_*` in `ekt.h`, in the same `libekt` as the rest of the
  engine (one library and one header for the Unity, Godot and Unreal
  plugins; the CPU-only build `--no-default-features` is small).
- Comparing two files today: `ekt_sync_first_divergence` (C) or
  `ekit_sync::first_divergence` (Rust), which return and print the report;
  the two demos below call them.
- **Not in this release:** the Workbench commands
  `ekit-check --first-divergence a.ekitsync b.ekitsync` and
  `ekit-view --sync a.ekitsync [b.ekitsync]`. The released Workbench reads
  replay files only and answers `bad magic` to an `.ekitsync` file; its
  sync-tracer support is in a separate pull request that has not shipped.
  Where this page shows those commands they describe that later release.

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
fills, as the two demos below do. With a Workbench that has sync-tracer
support (not in this release) the same comparison is one command:

```text
ekit-check --first-divergence host.ekitsync client.ekitsync    # not in this release
```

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
and `ekit-check --first-divergence` once the Workbench has sync-tracer
support (not in this release), match ticks by number (two rings of
different sizes still line up), and take apart the first common tick whose
hash differs:

1. the channels whose summaries differ there (the report picks the one
   whose first differing record came earliest in A's record order: the game
   records in simulation order, so that is the first thing that went wrong;
   without records, the lowest id);
2. the first record that differs on it: another entity, kind, length, or
   value, with the first differing byte, its element, both values decoded,
   and both elements' bits;
3. a session summary: every channel that ever differs, by the first tick it
   differs at, and in how many common ticks.

`ekit-check` (not in this release for `.ekitsync` files) will exit 0 when
the files agree, 1 when they diverge (or share no tick), 2 for a bad file,
like the replay comparison.

## Tests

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
- CI runs both demos on Linux x86_64, CPU-only and Linux ARM64, and the
  crate's tests under wasmtime (`wasm32-wasip1`).
