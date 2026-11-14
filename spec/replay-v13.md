# Fatelock replay file, format 13: compact recordings

Status: normative. Document revision 3 of this addendum. It extends the
replay file of formats 1 to 12 (`replay-v7.md`, `replay-v12.md`) with a
compact body; every record keeps the layout format 12 gives it. Reference:
`ekit-core` `replay.rs` (`ReplayLog`, `ReplayFile`, `upgrade_replay`,
`expand_replay`) and `replay/frames.rs`. Conformance vectors:
`replay/format13-*`.

As before, everything is little-endian, there is no padding unless stated,
and a reader MUST refuse (an error, never a crash and never an allocation
larger than the file justifies: section 3, "Bounds") a file that is
truncated, has bytes after its end or breaks a rule below. Through the C ABI a refused file returns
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
the realistic case. Measured after the build (appendix A): 23.1 bytes a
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
row** (1,210 measured, appendix A).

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
old tools a format-12 file.

**Where the compression happens (decision `replay13-tie-break`).** The
log's ring holds the plain format-12 records, exactly as before this
format: recording a call costs what it cost (a copy), allocates nothing,
and a 1 GiB ring holds 88 ticks of 10,000 units. The frames are coded
when the file is written (`ekt_replay_write` streams them to disk one
record at a time; `to_bytes`, `ekt_replay_write_memory` and the trims code
the same frames in memory) and by `upgrade_replay`. Two builds that coded
the frames into the ring at record time missed the cost budget below
(appendix A) and were replaced. Nothing about `ekt_replay_create`,
`capacity_bytes` or the record calls changed.

**Cost budget** (the tie-break decision). At 10,000 rows, measured
interleaved with the format-12 build: a realistic recorded tick's median at
most 1.5 times format 12's, p99 and every tick at most 6 ms, the worst
case's median at most 4 ms, and the realistic file under 100 bytes a row.
Coding in the ring met the size and (with raw key frames and a hot-section
early-out) the worst case, but not the realistic median (2.3 to 3.4 times)
or the 6 ms ceiling (appendix A), so the ring stays plain and the coding
moves to the write: recording now costs exactly what format 12 costs.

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
and a body whose **first frame is not a key frame**.

**The checksum frame.** A file the reference writer writes ends with one
more frame, which holds no record: `RECZ`, marker `0x5245434B` (`RECK`),
flags 0, `n` = 32, and as its payload the SHA-256 (FIPS 180-4) of every
byte of the file before this frame, with the header's `words` field (bytes
32 to 35) read as four zero bytes (a streaming writer fills it in last; a
wrong `words` is refused anyway, as the body's length). It is counted in
`words` and not in `record_count`. A reader that finds a `RECK` frame MUST
refuse the file unless that frame is the file's last 48 bytes, has flags
0 and `n` = 32, and its payload is that hash ("checksum does not match").
A file without a `RECK` frame (written before revision 3 of this
document) is read as before. The checksum covers the header, the brain,
the adapter and every frame, so a damaged byte that no record re-decides
(an unused candidate slot, `dropped_before`, a report word) is refused
too: of 2,000 files with 1 to 8 random bits flipped, 86 passed as valid
before the checksum frame (4.3 %; the round-4 tester measured 7.4 % on
other files), 0 after. It costs nothing at record time; writing a full
1 GiB ring of 88 ticks of 10,000 rows (a 20 MB file) hashes it in about
0.1 s (`to_bytes` 0.21 s before, 0.32 s after, same machine). A frame holds exactly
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

**Bounds (what a file justifies).** A mode-0 token is at least 2 bytes
and yields, past the end of its base section, at most 64 zero words plus
its `k` coded words, which take a tag byte a pair; a raw word takes 4
bytes. So a section yields at most its base section's words plus **32
words for each payload byte** that follows its `mode` byte, and a frame
of `n` payload bytes whose class's bases hold `B` words yields at most
`B + 32 n` words: 128 bytes of record a payload byte is the worst-case
expansion past the bases (a key frame of zero words; the reference writer
reaches it and never passes it, because its zero runs past the base are
at most 64 words and every token it writes is at least 2 bytes). A frame
that repeats its bases costs a few bytes a section, so a whole file's
records have no fixed ratio to its size; they are capped instead: all
frames of a file together decode to at most **2^28 words (1 GiB)**, the
largest ring a log may have (`MAX_REPLAY_BYTES`). Every file written
from a log holds at most what its ring held, and `upgrade_replay` refuses
to write a file over the cap. A reader MUST refuse, **before decoding the
words concerned**:

* a section whose `len` is more than its base section's words plus 32
  times the payload bytes left after its `mode` byte;
* a frame whose first decoded word is not its `marker`;
* once the record's head is decoded (its counts), a frame whose record,
  as format 12 counts its words, is longer than `B + 32 n`, longer than
  the words the file may still decode to, or shorter than a section that
  is already open;
* a section that would take the file past 2^28 decoded words;
* a decision frame past the header's `record_count` (checked frame by
  frame, not once every frame is decoded).

A reader that keeps these rules allocates at most: one frame's words,
reserved once their record's length is known (at most `B + 32 n` words);
the bases (the previous frame of each class); and the decoded records (at
most 1 GiB of words in all). The tester's hostile files of review round 4
(one key frame of 1 to 32 MB, a section `len` of `0x0FFFFFFF` or
`0xFFFFFFFF`, the token `z = 64, k = 0` repeated) asked the reference
reader for 134 MB to 4.3 GB before this rule and are refused now with no
allocation over 1 KB; the fuzz seeds `compact13-token-flood`,
`-zero-flood-no-marker`, `-head-past-bytes` and `-delta-flood` keep the
shapes.

**What the reference writer chooses** (informative; any choice decodes):
the sections follow the record's parts in format-12 order (`RECT`: header,
inputs, rows, before, after, modes, runs, list, chosen, outcomes,
residents, life before, life after, report; the older decision records:
header, inputs, rows, before, after, modes, routine rows, board, squad,
residents, life before, life after, report, absent parts as empty
sections, so row `r` of a part always meets row `r` of the previous call);
a `z` run is at least 4 unchanged words; a word takes the class with the
fewest bytes (low before high on a tie); a section whose code would be
longer than `4 * len` bytes is stored raw, and so is a section of at least
16 words, with a base at least as long as its first 64 words, of which
more than three quarters differ from the base (checked before coding it).
A key frame comes first and after every 32 decision frames, so a written
file always starts with a key.

## 4. Upgrade and expand

* `upgrade_replay(bytes)`: any readable file (formats 1 to 13) to format
  13, ending with the checksum frame. Records of formats 1 to 4 (8
  targets, no reserved words) and life records of formats 8 to 10
  (34-word resident rows) are widened the way the reader widens them;
  every other record is copied word for word. A format-13 file comes back
  unchanged (one written without a checksum frame stays without one).
* `expand_replay(bytes)`: a format-13 file to the format the format-12
  writer would have written for the same records (12 with a think record,
  else 11 with life records or events, 10 with routine records, 9 with
  squad records, 7 with perception records, else 6), header, brain,
  adapter, counts and record words identical (the checksum frame is
  dropped: older formats have none). A file of formats 1 to 12 comes back
  unchanged. `expand(upgrade(f))` re-decides as `f` bit for bit;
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
  result, or decode with `ReplayFile`. A walker of frames stops at the
  `RECK` checksum frame; a test that changes a byte of a written file on
  purpose now gets "checksum does not match" unless it expands first.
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
13 November 2026, **under load** (the self-hosted CI runner and other
sessions' builds ran at the same time), so absolute times are noisy; each
format-13 build was run **interleaved** with the format-12 build (step-0
commit `5131936`, the same `replay_size` program) in the same minutes.
Command: `EKT_TICKS=300 cargo run --release -p ekit-core --example
replay_size -- record` (and `-- compare <files>` for the goldens). Bytes
per row: the whole file (header, brain, adapter, records) divided by rows
held times ticks held. Times are per recorded tick; "key" is the median of
every 32nd call (a key frame where the build codes in the ring); `to_bytes`
is producing the whole file image from the ring.

Four builds:

* **F12**: format 12, the plain ring (before this format).
* **F13-ring-1**: the first format-13 build, frames coded into the ring at
  record time, key frames token-coded (commit `f8681a8`; 2 interleaved runs).
* **F13-ring-2**: the tie-break's step 1, the bounded attempt in the ring:
  key frames stored raw, a hot-section early-out, a 16-word chunked
  compare (not committed; 3 interleaved runs).
* **F13 (taken, step 2)**: the plain ring at record time (F12's code) and
  the frames coded when the file is written (3 interleaved runs).

### A.1 10,000 rows (the budget)

| Workload | Build | Ticks held | Bytes per row | Median ms | p99 ms | Max ms | Key ms | `to_bytes` ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| realistic | F12 | 88 | 1,216 | 1.39-1.58 | 2.35-3.11 | 2.7-3.6 | - | 1,540-2,071 |
| realistic | F13-ring-1 | 300 | 22.7 | 3.50-4.01 | 13.8-13.9 | - | 11.0-13.4 | 27-31 |
| realistic | F13-ring-2 | 300 | 59.4 | 3.12-5.24 | 5.0-14.5 | 5.1-21.9 | 3.2-4.2 | 46-58 |
| realistic | **F13** | 88 | **23.1** | **1.44-1.47** | **2.33-2.46** | **2.5-4.6** | - | **311-334** |
| worst case | F12 | 88 | 1,216 | 1.42-1.89 | 2.33-3.72 | 2.6-6.6 | - | 1,440-2,155 |
| worst case | F13-ring-1 | 76 | 1,026 | 28.8-53.8 | 50.7-92.2 | - | 31.9-52.9 | 322-338 |
| worst case | F13-ring-2 | 76 | 1,216 | 2.83-3.26 | 4.6-5.3 | 5.9-7.6 | 2.9-3.3 | 252-301 |
| worst case | **F13** | 88 | 1,210 | **1.37-1.44** | **2.18-2.49** | **2.5-5.3** | - | 1,142-2,036 |

(The F13-ring-1 max column was not recorded; the tool printed it from the
second attempt on.)

**The budget against the builds.** F13-ring-1 met the size only.
F13-ring-2 (step 1) met the size (59.4 bytes a row, key frames included)
and the worst case (median 2.8 to 3.3 ms), but not the realistic median
(2.3 to 3.4 times F12; the budget is 1.5 times), nor p99 and max at most
6 ms (one run had p99 14.5 and a 21.9 ms tick). The floor is the compare
itself: a delta frame reads the new record and the previous one (24 MB at
10,000 rows), about what F12's copy costs, and the per-change work comes
on top. So **step 2 was taken**: F13 records exactly as F12 does (the
same medians within noise, nothing allocated) and is 53 times smaller on
the realistic battle (23.1 bytes a row); writing the file costs a third of a second instead of
1.5 to 2 seconds, because there is 50 times less to write. The cost is
history: the ring holds 88 ticks of 10,000 units per GiB, as before (the
in-ring builds held about 4,700). The worst case gains nothing (its
sections are stored raw) and takes as long to write as F12.

The F13 rows' times are the 3 interleaved runs; its sizes are from a
fourth run after the hot-section rule was narrowed to sections with a base
and more than three quarters of the sampled words changed (the recording
path did not change; that run's medians, 1.33 to 1.39 ms, agree).

`ekt_replay_write` streams the frames to the file one record at a time
(a file of 88 ticks of 10,000 rows never exists whole in memory);
`to_bytes`, `ekt_replay_write_memory` and the trims build the image in
memory.

### A.2 2,000 rows

| Workload | Build | Bytes per row | Median ms | p99 ms | Max ms | `to_bytes` ms |
|---|---|---:|---:|---:|---:|---:|
| realistic | F12 | 1,216 | 0.21-0.40 | 0.47-2.29 | 0.6-1.3 | 903-1,977 |
| realistic | F13-ring-1 | 21.2 | 0.56-0.72 | 2.0-2.9 | - | 3-5 |
| realistic | F13-ring-2 | 58.0 | 0.59-0.83 | 1.2-1.7 | 1.7-2.3 | 9-13 |
| realistic | **F13** | **21.3** | **0.21-0.24** | **0.50-0.60** | **0.6-0.8** | **179-230** |

### A.3 The golden battles (formats 4 to 12, upgraded)

Body bytes (records only, without the embedded brain and adapter) per
row, `upgrade_replay` (the writer's coding). The goldens are short test
battles (6 to 48 rows, 12 to 64 calls) with random inputs, so a key frame
is a large share and inputs change almost every tick.

| File | Rows | Format 12 | Format 13 | Ratio |
|---|---:|---:|---:|---:|
| `battle` | 576 | 1,217 | 102.5 | 11.9x |
| `battle-considerations` | 576 | 1,217 | 103.7 | 11.7x |
| `battle-modes` | 1,152 | 1,233 | 65.4 | 18.8x |
| `battle-perception` | 896 | 2,237 | 150.2 | 14.9x |
| `battle-life` | 384 | 1,601 | 93.9 | 17.0x |
| `battle-squad` | 288 | 1,268 | 94.7 | 13.4x |
| `village-routine` | 768 | 1,398 | 64.7 | 21.6x |
| `company-orders` | 640 | 1,401 | 44.5 | 31.5x |
| vector `format12-think` | 64 | 1,364 | 133.1 | 10.2x |

(F13-ring-1's coder gave 44.5 to 150.2, the same files over 100.)

**"Under 100 bytes a row":** met for the realistic battle at 2,000 and
10,000 rows (21 to 23) and for five of the nine golden files (45 to 94);
not met for `battle` and `battle-considerations` (about 103: random inputs
every tick), `battle-perception` (150: a 968-byte perception record per
row) and `format12-think` (133: four calls, one a key frame); not met, and
not meetable, for the worst case (1,210).

## Revision history

| Revision | Suite | Changes |
|---|---|---|
| 1 | 2.6.0 | Replay format 13: compact frames, `upgrade_replay` and `expand_replay`. |
| 3 | 2.6.0 | Section 2: the `RECK` checksum frame (SHA-256 of the file before it) that every written file ends with; a file without one still reads (review round 4, tester finding 4). |
| 2 | 2.6.0 | Section 3 "Bounds": a section, a frame and a file are refused before they decode more words than their bytes, their record's head or the 1 GiB cap allow; the decision-frame count is checked frame by frame (review round 4, tester finding 1). No file the writer wrote changes. |
