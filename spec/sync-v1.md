# Sync trace file (`.ekitsync`), version 1

A sync trace holds, tick by tick, what a game chose to record of its own
simulation (positions, health, RNG state, the AI's decisions), each tick
with a hash. Two peers that disagree exchange files, and a reader names the
first tick, channel, record and byte where they differ. This document
fixes the file `ekt_sync_write` and `ekt_sync_write_file` produce and the
two hashes in it (EKIT-SYNCHASH v1), so a tool in any language can read a
file and a peer can compute the hashes without this library.

It describes the format as shipped; it changes nothing. How to record well
and how to compare are in [`docs/sync-tracer.md`](../docs/sync-tracer.md).
Reference: `crates/ekit-sync/src/file.rs` (reader and layout),
`crates/ekit-sync/src/log.rs` (writer), `crates/ekit-sync/src/lib.rs`
(hash).

The file is its own container with its own magic and version. It is not a
replay (`UAEREPL1`, [replay-v7.md](replay-v7.md)) and shares nothing with
one.

## 1. Conventions

Every integer is little-endian. There is no padding and no alignment: a
field starts where the one before it ends. `u16`, `u32` and `u64` are
unsigned. FNV-1a 64 is

```text
fnv(h, byte) = (h XOR byte) * 0x00000100000001b3     (wrapping u64)
start        = 0xcbf29ce484222325
```

and "FNV-1a of bytes, from `h`" folds each byte in order, starting at `h`.

## 2. Layout

```text
file header, 48 bytes
  0  magic            8 bytes  "EKITSYNC" (45 4b 49 54 53 59 4e 43)
  8  version          u32      1
 12  flags            u32      log flags (section 3)
 16  ring_ticks       u32      the log's ring size in ticks; 0 = no ring
 20  channel_count    u32      entries in the channel table
 24  tick_count       u32      tick blocks in the file
 28  reserved         u32      0
 32  ticks_dropped    u64      ticks the log began that are not in the file
 40  ticks_truncated  u64      ticks whose records did not fit (whole session)

channel table, channel_count entries, by strictly ascending id
  id        u32
  name_len  u32      0 = unnamed; a version 1 writer writes at most 63
  name      name_len bytes of UTF-8, not terminated

ticks, tick_count blocks, by strictly ascending tick number
  tick header, 32 bytes
    0  tick           u64      the game's tick number
    8  hash           u64      the tick hash (section 5)
   16  flags          u32      tick flags (section 3)
   20  summary_count  u32      channels with at least one record this tick
   24  record_count   u32      records stored in this block
   28  records_bytes  u32      bytes of those records, headers included
  records, record_count entries, in the order they were recorded
    channel   u32
    kind      u16      section 4
    reserved  u16      0
    entity    u64      the game's id for what the record is about;
                       0xFFFFFFFFFFFFFFFF = no entity
    len       u32      bytes of data
    data      len bytes
  channel summaries, summary_count entries, by strictly ascending channel id
    channel   u32
    count     u32      records on the channel this tick
    hash      u64      the channel hash (section 5)

trailer, 8 bytes
  checksum  u64      FNV-1a of every byte before it, from `start`
```

A log holds at most 256 channels. A version 1 writer lists every channel
that was named or recorded on since the log was opened or cleared, also
those whose ticks are no longer in the file. A reader MUST accept a record
or a summary on a channel the table lacks, as an unnamed channel.

`ticks_dropped` counts ticks that were begun but are not in the file: a
ring evicted them, or a log without a ring was full. `ticks_truncated`
counts, over the whole session, ticks whose records did not fit the log's
storage. Neither is needed to read the ticks that are present.

## 3. Flags

Log flags (file header):

| Bit | Name | Meaning |
|---|---|---|
| 1 | `EKT_SYNC_HASH_ONLY` | The log kept hashes only. Every tick has `record_count` 0 and `records_bytes` 0; summaries and hashes are complete. |
| 2 | `EKT_SYNC_CANONICAL_NAN` | Every NaN of a float element (kinds 5, 6, and the score of kind 7) was replaced by the canonical NaN before it was hashed and stored: bits `0x7fc00000` (`f32`), `0x7ff8000000000000` (`f64`). No other value was changed (`-0.0` and `0.0` stay different). |

Tick flags (tick header):

| Bit | Name | Meaning |
|---|---|---|
| 1 | `TICK_RECORDS_DROPPED` | This tick's records did not fit and are not in the file (`record_count` 0); its summaries and hashes are complete. |

A version 1 writer sets no other bit of either flags word (a log is not
opened with a flag the library does not know). The reference reader does
not check the other bits.

## 4. Record kinds

`data` holds `len / size` elements, each little-endian whatever the CPU
that wrote it; floats are stored by their bits.

| Kind | Name | Element size | Element |
|---|---|---|---|
| 0 | bytes | 1 | Raw bytes, as the game gave them. |
| 1 | u32 | 4 | `u32` |
| 2 | u64 | 8 | `u64` |
| 3 | i32 | 4 | `i32` (two's complement) |
| 4 | i64 | 8 | `i64` (two's complement) |
| 5 | f32 | 4 | IEEE 754 binary32, its bits |
| 6 | f64 | 8 | IEEE 754 binary64, its bits |
| 7 | decision | 20 | One `EktDecision`: `verb_id`, `action_id`, `target_id`, `waypoint_id` (`u32` each), `score` (`f32` bits). |
| 8 | AI hash | 8 | One EKIT-AIHASH v1 value ([aihash-v1.md](aihash-v1.md)), `u64`. |

`len` MUST be a multiple of the kind's element size, and `kind` MUST be 0
to 8. A record of length 0 is valid.

The file does not say what a channel's records mean beyond their kind: a
kind 5 record of three elements may be a position or three unrelated
numbers. That is the game's knowledge (a later version may carry it).

## 5. EKIT-SYNCHASH v1

Fixed: a different definition would have another name. Both hashes are
computed from what was recorded, after the canonical-NaN replacement when
that flag is set, and do not depend on whether the records were stored.

**Channel hash** of a tick: from `start`, for each record of that channel
this tick, in the order recorded, FNV-1a of

```text
entity (u64, 8 bytes), kind (u16, 2 bytes), len (u32, 4 bytes), data (len bytes)
```

**Tick hash**: from `start`, FNV-1a of

```text
tick (u64, 8 bytes)
then, for each channel with at least one record this tick, by ascending id:
    channel id (u32, 4 bytes), record count (u32, 4 bytes), channel hash (u64, 8 bytes)
```

So the order of records within a channel changes the hashes, and the order
in which channels were recorded within a tick does not. A tick with no
record has the hash of its tick number alone.

Worked example. Tick 7 with three records, recorded in this order:

| Channel | Entity | Kind | Data |
|---|---|---|---|
| 9 | 1 | 1 (u32) | `0xdeadbeef` |
| 2 | 10 | 5 (f32) | `1.5`, `-2.0` |
| 2 | 11 | 0 (bytes) | `"abc"` |

The tick hash folds channel 2 (two records) before channel 9 and is
`0x818abdf96c7005f2`
(`crates/ekit-sync/tests/sync.rs::tick_hash_is_the_documented_one_and_never_changes`
recomputes it from the text above and pins the value).

## 6. Reading

A reader MUST refuse a file, and report why, when:

1. it is shorter than 8 bytes or does not start with the magic;
2. it is shorter than 56 bytes (a header and a trailer);
3. `version` is not 1;
4. the checksum does not equal FNV-1a of every byte before the trailer;
5. a field or a block runs past the end of the file;
6. a channel name is not UTF-8, or the channel table is not in strictly
   ascending id order;
7. the ticks are not in strictly ascending tick order;
8. a record's `kind` is above 8 or its `len` is not a multiple of the
   kind's element size;
9. a tick's records do not end exactly `records_bytes` after they start;
10. a tick's summaries are not in strictly ascending channel order;
11. a tick's `hash` is not the tick hash of its number and summaries;
12. the file is hash-only, or the tick has `TICK_RECORDS_DROPPED`, and
    `record_count` is not 0;
13. otherwise (the tick's records are in the file): a record names a
    channel with no summary in that tick, or a summary's `count` or `hash`
    is not what the tick's records of that channel give;
14. bytes remain between the last tick block and the trailer.

The reference reader checks in this order where the order can be observed:
1, 2, 3, 4, then the body front to back.

A reader MUST NOT treat `reserved` fields as an error when they are not 0
(the reference reader does not read them); a version 1 writer writes 0.

## 7. Writing

A tick that is still open (begun, not ended) is not in the file. With a
ring of N ticks the file holds at most the last N ended ticks, fewer when
the log's storage filled first; without a ring it holds the first ticks
recorded until the storage was full. Ticks are written by ascending tick
number, and a log refuses a tick number that is not above the last one, so
the order in the file is the order they happened.

A tick block is the same bytes in the log's memory as in the file, so
writing a file copies; it allocates nothing when the caller supplies the
buffer (`ekt_sync_write`).

## 8. Compatibility

`version` changes when a reader of the old version would misread the file.
A version 1 reader refuses any other version. Version 2 is planned to carry
each channel's field schema (what `ekt_sync_describe_channel`, the reserved
slot of the 1.0 core, will record); EKIT-SYNCHASH v1 does not change with
it.

## Revision history

| Revision | Suite | Changes |
|---|---|---|
| 1 | 2.5.0 | First version: the format `ekit-sync` has written since it was added, described; no change to it. |
