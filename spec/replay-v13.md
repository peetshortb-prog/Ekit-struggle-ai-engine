# Ekit replay file, format 13: compact recordings

Status: normative. Document revision 1 of this addendum. It extends the
replay file of formats 1 to 12 (`replay-v7.md`, `replay-v12.md`) with a
compact body; every record keeps the layout format 12 gives it. Reference:
`ekit-core` `replay.rs` (`ReplayLog`, `ReplayFile`, `upgrade_replay`,
`expand_replay`) and `replay/frames.rs`. Conformance vectors:
`replay/format13-*`.

As before, everything is little-endian, there is no padding unless stated,
and a reader MUST refuse (an error, never a crash and never an allocation
larger than the file justifies) a file that is truncated, has bytes after
its end or breaks a rule below. Through the C ABI a refused file returns
`EKT_STATUS_INVALID_ARGUMENT` (2).

## 0. Why, and the one-page check

**The request** (buyer 1, a lockstep RTS network programmer, review round
3): a recording costs 1,216 bytes per row per tick (1.07 GB for 88 ticks of
10,000 units, which is exactly the 1 GiB ring cap); he asks for "under 100
bytes a row". The runtime engineer measured 11.6 MB per tick at 10,000 rows
and found the 1,156-byte `EktNpcCandidates` row is the volume.

**Where the bytes go today** (measured with
`cargo run --release -p ekit-core --example replay_size -- groups|record`,
format 12 layout; "changed" = differs from the same word of the same row of
the previous record of the same kind):

| Recording | rows x records | candidates (1,156 B) not 0 / changed | inputs not 0 / changed | decisions before+after (40 B) changed | file B/row |
|---|---|---:|---:|---:|---:|
| golden `battle` (format 4) | 48 x 12 | 29.7 % / 6.5 % | 100 % / 96 % | 61 % | 1,204 |
| golden `battle-modes` (6, + modes 16 B) | 48 x 24 | 27.0 % / 3.3 % | 66 % / 65 % | 42 % | 1,236 |
| golden `battle-perception` (7, + perception 968 B) | 16 x 56 | 30.8 % / 2.6 % | 52 % / 31 % | 24 % | 2,241 |
| golden `battle-life` (11, + life 364 B) | 6 x 64 | 27.0 % / 2.6 % | 100 % / 66 % | 25 % | 1,605 |
| golden `battle-squad` (9, + squad 48 B) | 18 x 16 | 26.5 % / 4.4 % | 100 % / 99 % | 66 % | 1,271 |
| golden `village-routine` (10, + routine 160 B) | 12 x 64 | 24.8 % / 0.9 % | 64 % / 62 % | 30 % | 1,401 |
| vector `format12-think` (12, + options 139 B) | 16 x 4 | 24.5 % / 6.1 % | 84 % / 92 % | 60 % | 1,391 |
| synthetic RTS, 10,000 rows (appendix A.1) | 10,000 x 300 | 26.2 % / 1.1 % | 86 % / 11 % | 8 % | 1,216 |
| worst case, 10,000 rows (A.1) | 10,000 x 300 | 92.6 % / 91.6 % | 100 % / 100 % | 80 % | 1,216 |

So 95 % of a plain row is the candidate block, three quarters of it is 0
(unused target, waypoint, verb and feature slots), and from one tick to the
next about 1 % of it changes. The goldens are short test battles with
random inputs, so their inputs and decisions change far more than a game's;
the synthetic battle (60 % of squads idle, 25 % moving, 15 % fighting) is
the realistic case. Measured after the build (appendix A): 22.7 bytes a
row at 10,000 rows, 45 to 150 for the goldens.

**What reaches the target:** store each record as the XOR of its words with
the same words of the previous record of its kind, and code that sparsely:
runs of unchanged words cost one or two bytes, a changed word costs a 4-bit
class and only its significant bytes. A row that did not change costs
nothing but its share of a run; a key frame (no previous record) is the
same code against zeros, so unused slots still cost almost nothing.
Estimated from the table: about 4.5 changed words per row per tick at 3 to
4 bytes, plus run tokens, about 20 bytes a row; a key frame about 270 bytes
a row, one in 32 ticks, about 8; **about 30 bytes a row** for the realistic
battle, 60 to 120 for the goldens (random inputs, short files). **Worst
case**: every word new every tick cannot be under 100 bytes: a section that
codes larger than its raw words is stored raw, so the worst case is the
format-12 size plus 16 bytes a frame and 6 a section, **about 1,216 bytes a
row** (1,026 measured, appendix A).

**The gate (feature freeze).** No existing function's signature, struct or
size changes, and no function is added to `ekt_core.h` or
`ekt_experimental.h`. `ekt_replay_create` and the write path have no flag
bit or reserved word to ask for a format, so **format 13 is simply what the
writer produces** for any log that holds a record. This is acceptable
because (a) the 1.0 API decision (api-1.0-round3 Q3) says the replay
file's size and layout are not part of the ABI, only the format number and
the reader; (b) every reader in this repository (`ReplayFile`,
`ekt_replay_check_file`, `_digest_file`, `_check_memory`, `_trim_file`,
the desync-check kit) goes through one decoder that reads formats 1 to 13;
(c) old files stay readable forever and `expand_replay` turns a format-13
file back into the exact format the old writer chose, for old tools; (d)
the buyer gets the smaller files with no code change. Exceptions kept on
purpose: a log with **no** records is still written as format 6 (the
"empty replay file" the Workbench's live-attach hello carries, followed by
plain records), and `expand_replay` / the `replay_convert` example give
old tools a format-12 file. Behaviour changes, all documented:
`capacity_bytes` now counts compact frames (a 1 GiB ring holds about 40
times more ticks), `ekt_replay_create` needs at most 112 more bytes than one raw
record of `max_rows` rows, and the log keeps the previous record of each
kind (one record of `max_rows` plain rows is allocated at create; a
larger or different record shape grows these buffers on its first call,
then never again).

**Cost budget.** Recording must stay allocation-free per tick after that
first call of each shape, and a delta tick at 10,000 realistic rows must
cost no more than format 12's median on the same machine in the same run
(it reads two copies of the rows instead of copying one: about the same
memory traffic, and it writes 40 times fewer bytes). A key tick costs more
(it codes every non-zero word); its cost is reported as the p99. **Measured
(appendix A): not met** - about 2.2 to 2.5 times format 12's median at
10,000 rows, key-frame ticks about 7 times.

**Random access.** Every frame starts with its length and a key flag, so a
viewer or bisect tool indexes a file by hopping frame headers (16 bytes
each, no decoding) and decodes from the nearest key frame at or before the
record it wants: at most 31 delta frames with the writer's default. No
index block is stored; one pass over the headers builds it.

**Determinism.** A frame decodes to exactly the words format 12 stores for
that record, and the reader then parses them with the format-12 code: a
decoded format-13 file gives back exactly the records, rows and bits of a
format-12 file of the same session, so the replay check, the digest,
Blameline and first-divergence see no difference. The writer is a pure
function of the recorded calls (no clock, no thread count, no address).

## 1. Header

The format-12 header with `format_version` = 13 (magic, version, math
version, brain length, adapter length, `record_count`, `dropped_before`,
`words`, the brain, the adapter). `words` is the length of the body in
4-byte words; `record_count` counts decision frames (below).

## 2. Body: frames

The body is a sequence of frames, each a multiple of 4 bytes:

| Bytes | Field |
|---|---|
| 4 | `0x5245435A` (`RECZ`) |
| 4 | `marker`: the marker of the record it holds (`RECD`, `RECM`, `RECS`, `RECP`, `RECL`, `RECO`, `RECR`, `RECT`) |
| 4 | `flags`: bit 0 = key frame; every other bit MUST be 0 |
| 4 | `n`: payload bytes |
| `n` | payload: the record's sections (section 3) |
| 0 to 3 | zero bytes up to a multiple of 4 |

A reader MUST refuse: a frame whose first word is not `RECZ`, an unknown
`marker`, unknown flag bits, `n` past the end of the body, non-zero padding,
and a body whose **first frame is not a key frame**. A frame holds exactly
one record: its payload decodes to words (section 3) whose first word MUST
equal `marker`, and those words MUST parse as one record of format 12
(replay-v12 and the documents it extends) and nothing more. `RECP` and
`RECO` frames are perception records and life events; every other marker is
a decision record and counts in `record_count`. Records keep their order and
grouping (perception and life events belong to the next decision record).

## 3. Sections and their code

A payload is 1 to 16 **sections**, back to back. Section `s` of a frame is
coded against the **base**: section `s` of the previous frame of the same
**class** since the last key frame, where the classes are *perception*
(`RECP`), *life event* (`RECO`) and *decision* (every other marker; all
decision markers share one class). A key frame first empties every class's
base. Word `i` of the base is the base section's word `i` when it has one,
else 0. After a frame, its sections become its class's base.

A section is:

| Field | |
|---|---|
| varint `len` | words in the section |
| byte `mode` | 0 coded, 1 raw; anything else MUST be refused |
| data | mode 1: `len` words, 4 bytes each, **not** XORed (the words themselves); mode 0: tokens |

Mode-0 tokens repeat until `len` words are out: varint `z`, varint `k`,
then `k` coded words. `z + k` MUST be at least 1 and at most the words
left. The `z` words are the base's words (unchanged); the part of a
`z` run past the end of the base section MUST be at most 64 words (it is
zeros: the cap bounds what a byte can expand to). The `k` words come in
pairs, each pair a tag byte (low nibble: the first word's class, high
nibble: the second's, 0 when `k` is odd and the pair has one word) and then
each word's bytes; a word is `base ^ x` where `x` is given by its class:

| Class | Bytes | `x` |
|---|---|---|
| 0 | 0 | 0 |
| 1 to 4 | 1 to 4 | those bytes, little-endian |
| 5 to 7 | 1 to 3 | those bytes, little-endian, shifted left by `32 - 8 * bytes` |
| 8 | 0 | `0xFFFFFFFF` |
| 9 to 15 | | MUST be refused |

A varint is LEB128 (7 bits a byte, low first) of at most 5 bytes and at
most `u32::MAX`. The payload MUST end exactly at a section's end.

A reader allocates for what it has decoded, never for a `len` it has not
yet seen words for, so a frame of `n` payload bytes yields at most its
base's words plus 64 words a byte.

**What the reference writer chooses** (informative; any choice decodes):
the sections follow the record's parts in format-12 order (`RECT`: header,
inputs, rows, before, after, modes, runs, list, chosen, outcomes,
residents, life before, life after, report; the older decision records:
header, inputs, rows, before, after, modes, routine rows, board, squad,
residents, life before, life after, report, absent parts as empty
sections, so row `r` of a part always meets row `r` of the previous call);
a `z` run is at least 4 unchanged words; a word takes the class with the
fewest bytes (low before high on a tie); a section whose code would be
longer than `4 * len` bytes is stored raw. A key frame comes first, after
32 decision frames, and whenever the frames since the last key plus a
record's largest frame would pass half the ring. The ring drops whole
groups (a key frame and the frames after it), so a written file always
starts with a key.

## 4. Upgrade and expand

* `upgrade_replay(bytes)`: any readable file (formats 1 to 13) to format
  13. Records of formats 1 to 4 (8 targets, no reserved words) and life
  records of formats 8 to 10 (34-word resident rows) are widened the way
  the reader widens them; every other record is copied word for word. A
  format-13 file comes back unchanged.
* `expand_replay(bytes)`: a format-13 file to the format the format-12
  writer would have written for the same records (12 with a think record,
  else 11 with life records or events, 10 with routine records, 9 with
  squad records, 7 with perception records, else 6), header, brain,
  adapter, counts and record words identical. A file of formats 1 to 12
  comes back unchanged. `expand(upgrade(f))` re-decides as `f` bit for bit;
  for a file the format-12 writer wrote it is `f` byte for byte.
* `trim_replay` / `ekt_replay_trim_file` / `ekt_replay_write_last` on a
  format-13 file expand, trim and upgrade again (the trimmed file starts
  with a key frame).
* The `replay_convert` example (`cargo run -p ekit-core --example
  replay_convert -- expand|upgrade IN OUT`) does both from a shell.

## 5. Compatibility

* Readers MUST read formats 1 to 13. The reference writer writes format 13
  for every log with a record and format 6 for an empty log.
* Format 13 adds no record kind and changes no record: the replay check,
  its report, the digest and every mismatch kind are as for format 12.
* A future record kind gets a marker and keeps this frame code; a reader
  refuses unknown markers.

## 6. Readers outside this repository (the Workbench)

A tool that links `ekit-core` at or after this format reads format 13 with
no change: `ReplayFile::from_bytes`, `replay_file`, `trim_replay` and the
C ABI's check calls decode it. What such a tool must still change:

* Code that reads record words from the file bytes itself (offsets past
  the header, record markers, `record_len`-style walkers, tampering in
  tests) sees frames, not records: run `expand_replay` first and walk the
  result, or decode with `ReplayFile`.
* Code that checks `format_version <= 12`, or maps a format number to
  features, must accept 13 (its records are format 12's).
* Code that writes a replay file by concatenating raw records (the live
  attach's `file_bytes`) is unaffected: an empty log is still written as
  the format-6 hello, and records it appends are plain format-12 records
  in a format-6 to 12 file.
* Tests that compare a written file's bytes or format number with a
  committed one: compare `expand_replay` of it, or the decoded records.
* A reader written from the specs alone adds sections 2 and 3: frames,
  the three base classes, key frames, sections, tokens and word classes,
  and the refusals listed there.

## Appendix A. Measurements

Machine: the owner's Windows 11 laptop, release build (Rust 1.100.0),
13 November 2026, **under load**: the self-hosted CI runner and another
session's `cargo test` were running at the same time, so absolute times
are high and noisy. Format 12 was measured from the step-0 commit
(`5131936`, the same `replay_size` program) **interleaved** with format 13,
two runs each, so both saw the same load. Command:
`EKT_TICKS=300 cargo run --release -p ekit-core --example replay_size -- record`
(and `-- compare <files>` for the goldens). "Bytes per row" is the whole
file (header, brain, adapter, records) divided by rows held times ticks
held.

### A.1 Synthetic RTS battle and the worst case (300 ticks, 1 GiB ring)

| Workload | Format | Ticks held | Bytes per row | Bytes per tick | Record ms median (run 1 / 2) | Record ms p99 (run 1 / 2) | Key-frame tick ms | `to_bytes` ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| realistic, 2,000 rows | 12 | 300 | 1,216 | 2.43 MB | 0.30 / 0.40 | 0.69 / 2.29 | - | 1,580 / 1,977 |
| realistic, 2,000 rows | **13** | 300 | **21.2** | 42 kB | 0.72 / 0.56 | 2.92 / 2.03 | 2.5 / 1.9 | 5 / 3 |
| realistic, 10,000 rows | 12 | 88 (ring full) | 1,216 | 12.2 MB | 1.58 / 1.76 | 3.11 / 3.08 | - | 1,742 / 2,071 |
| realistic, 10,000 rows | **13** | 300 | **22.7** | 227 kB | 4.01 / 3.50 | 13.8 / 13.9 | 13.4 / 11.0 | 31 / 27 |
| worst case, 10,000 rows | 12 | 88 (ring full) | 1,216 | 12.2 MB | 1.47 / 1.81 | 2.50 / 3.72 | - | 1,440 / 2,155 |
| worst case, 10,000 rows | **13** | 76 (ring full) | **1,026** | 10.3 MB | 28.8 / 53.8 | 50.7 / 92.2 | 31.9 / 52.9 | 338 / 322 |

The realistic battle (`examples/common/rts.rs`: squads of ten, 60 % idle,
25 % moving, 15 % fighting, a death every 500 fighting unit-ticks,
`verb_age_pulses` counting every tick) is 54 to 57 times smaller. A 1 GiB
ring holds about 4,700 ticks of 10,000 such units (format 12: 88). The
worst case (every slot used and new every tick) is 1,026 bytes a row,
smaller than format 12 only because legal verbs and small ids code in
fewer bytes; no row can go above the raw size plus 6 bytes a section and
16 a frame.

**Cost.** The budget in section 0 (a delta tick no slower than format
12's median) is **not met**: at 10,000 realistic rows a tick costs about
3.5 to 4.0 ms against 1.6 to 1.8 ms for format 12 in the same runs (about
2.2 to 2.5 times), and the one tick in 32 that writes a key frame 11 to
13 ms. A micro-benchmark on the same machine puts the floor near format
12's cost: comparing a 12 MB record with the previous one reads 24 MB
(2.7 to 3.2 ms there, against 1.9 to 2.9 ms for copying 12 MB), so a
delta frame cannot be much cheaper than a copy plus a compare; the rest is
the per-change work (about 45,000 changed words a tick). The worst case
costs 20 to 35 times format 12 (it codes every word, gives up and stores
the sections raw). Writing the file is 50 to 70 times faster (31 ms
instead of 1.7 s at 10,000 rows) because there is 50 times less of it.
Allocation: none per tick after the first call of a shape (the existing
allocation tests, with a warm-up call where the shape is new, and a
plain-call test from the first call).

### A.2 The golden battles (formats 4 to 12, upgraded)

Body bytes (records only, without the embedded brain and adapter) per
row. The goldens are short test battles (6 to 48 rows, 12 to 64 calls)
with random inputs, so a key frame is a large share and inputs change
almost every tick.

| File | Rows | Format 12 | Format 13 | Ratio |
|---|---:|---:|---:|---:|
| `battle` | 576 | 1,217 | 101.2 | 12.0x |
| `battle-considerations` | 576 | 1,217 | 102.2 | 11.9x |
| `battle-modes` | 1,152 | 1,233 | 65.2 | 18.9x |
| `battle-perception` | 896 | 2,237 | 150.2 | 14.9x |
| `battle-life` | 384 | 1,601 | 93.7 | 17.1x |
| `battle-squad` | 288 | 1,268 | 94.4 | 13.4x |
| `village-routine` | 768 | 1,398 | 64.6 | 21.6x |
| `company-orders` | 640 | 1,401 | 44.5 | 31.5x |
| vector `format12-think` | 64 | 1,364 | 128.1 | 10.6x |

**"Under 100 bytes a row":** met for the realistic battle at 2,000 and
10,000 rows (21 to 23) and for five of the nine golden files (45 to 94);
not met for `battle` and `battle-considerations` (101 to 102: random
inputs every tick), `battle-perception` (150: a perception record of 968
bytes a row beside every call) and `format12-think` (128: four calls, one
of them a key frame); not met, and not meetable, for the worst case
(1,026).

## Revision history

| Revision | Suite | Changes |
|---|---|---|
| 1 | 2.6.0 | Replay format 13: compact frames, `upgrade_replay` and `expand_replay`. |
