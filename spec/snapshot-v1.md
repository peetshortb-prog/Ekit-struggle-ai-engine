# Rollback snapshot, version 1

`ekt_snapshot` writes, and `ekt_restore` reads back, everything a later
think call depends on that the engine (not the game) holds, so a rollback
game can rewind the AI with the rest of its state and re-simulate to the
same bits. Reference: `crates/ekit-core/src/snapshot.rs`.

## 1. What it holds

| Part | Bit | What |
|---|---|---|
| Thinker | 1 | The tick of the thinker's last checked `ekt_think` call (`EktThinkArgs::flags` without `EKT_THINK_UNCHECKED`), or none. Nothing else of a thinker reaches the next call: its buffers are per-call scratch. |
| Life table | 2 | Every resident's state as `LIFE_ROW_WORDS` (45) words, the layout of replay format 11's life words (goal, plan, event ring, interrupt save, planner state). |
| Memory table | 4 | The table's `EktMemoryConfig` (32 words) and every row's perception memory (186 words, perception-v1 section 2.6). |

Not in it, because the game owns them and rolls them back itself: each
NPC's `EktNpcCandidates` (its last verb, verb age, mode and mode age), its
last `EktDecision`, the game's facts and events before they are pushed.

## 2. Byte layout (little-endian)

```text
offset 0   8 bytes  magic "EKSNAP01"
       8   u32      version = 1
      12   u32      parts (bits above)
      16   u32      total length in bytes, trailer included
      20   u32      reserved = 0
then, for each part present, in bit order:
  thinker: u32 has_tick (0 or 1), u32 reserved = 0, u64 tick (0 without)
  life:    u32 residents, u32 words per resident (45),
           residents x 45 u32
  memory:  u32 rows, u32 words per row (186), u32 config words (32),
           32 u32 config, rows x 186 u32
trailer:   u64 FNV-1a 64 (offset basis 0xcbf29ce484222325, prime
           0x100000001b3) of every byte before it
```

## 3. Restore

A reader MUST check, before it changes anything: the magic, the version,
that the parts equal the handles given, that the length equals the size of
those handles' snapshot and fits the buffer, the checksum, each part's
sizes (and the memory configuration, word for word), and that every life
and memory row is one the engine can produce (ring lengths and cursors in
range, a plan step and a saved plan step of at most 8, known goal-change
and planner codes). If any check fails nothing is
restored (`EKT_STATUS_BAD_SNAPSHOT`). The buffer may be longer than the
snapshot: the bytes after its length (the header's total length) are not
read, so a game can restore from a fixed-size slot. Both calls allocate
nothing.

## Revision history

| Revision | Suite | Changes |
|---|---|---|
| 1 | 2.4.0 | First version. |
