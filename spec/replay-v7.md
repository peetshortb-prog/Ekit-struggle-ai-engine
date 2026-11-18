# Fatelock replay file (format 7) and binary brain (format 15)

Status: superseded by [replay-v11.md](replay-v11.md) (replay formats 1 to
11, binary brain formats 9 to 18), which repeats everything here. Kept as
the format-7 document: the suite manifest and the `brain_binary/*`
vector descriptions name it. Document revision 2 (revision history at the
end; this document was `replay-v5.md` in revision 1). Reference: `ekit-core`
`replay.rs` (`ReplayLog`, `ReplayFile`), `brain.rs` (`Brain::to_bytes`,
`Brain::from_bytes`), `curve.rs` (`encode`, `decode`), `perception.rs` (the
words of a perception record). Conformance vectors: `replay/*`,
`brain_binary/*`, `think/mlp-binary`, `think/binary-twin-*`,
`brain_reject/binary-*`. The vector generator's own encoder of these layouts
is checked against the engine's writer byte for byte
(`the_spec_replay_encoder_writes_what_the_engine_writes`).

Both formats are **little-endian** throughout. `u16`, `u32`, `u64` are
unsigned integers; `f32` is stored as its IEEE 754 bits in a `u32` (NaN
payloads and the sign of zero are preserved). `name` is a `u16` byte length
(1..=256) followed by that many bytes of UTF-8. There is no padding and no
alignment anywhere.

Readers MUST refuse, with an error and never a crash, any file that is
truncated, has bytes after its end, or breaks a rule below. Through the C ABI
a refused file returns `EKT_STATUS_INVALID_ARGUMENT` (2).

## 1. Replay file

A replay file is a bug report: the brain, the adapter and the recorded
decision calls of one brain + adapter pair (with, since format 6, each row's
mode after the call, and since format 7, the perception calls that fed
them), enough to re-decide every call anywhere and compare bit for bit. The
engine records calls into a fixed ring of `u32` words (allocated once; the
oldest records go when it is full) and writes the file off the game's
pulse.

### 1.1 Header

| Offset | Type | Field |
|---|---|---|
| 0 | u64 | magic `0x314c504552454155` (the bytes `UAEREPL1`) |
| 8 | u32 | `format_version`, 1 to 7 |
| 12 | u32 | `math_version` (formats 2 to 7 only): the decision math the calls were decided with ([decision-math](decision-math-v3.md), now 3) |
| h | u32 | `brain_len` |
| h+4 | u32 | `adapter_len` |
| h+8 | u32 | `record_count`: decision records (section 1.2; perception records are not counted) |
| h+12 | u32 | `dropped_before`: decision records the ring dropped before the file was written (saturated at `u32::MAX`) |
| h+16 | u32 | `record_words`: the length of the record area in `u32` words |
| h+20 | bytes | `brain`: `brain_len` bytes, a binary brain (section 2) |
| | bytes | `adapter`: `adapter_len` bytes of UTF-8, the adapter's text (as `ObservationAdapter::to_text` writes it), checked against the brain |
| | u32[] | `record_words` words of records, oldest first |

`h` is 16 for formats 2 to 7 and 12 for format 1 (which has no
`math_version`; it reads as math version 1). A file MUST be at least 32
bytes, and at least 36 for formats 2 to 7. The record area MUST be exactly
`4 * record_words` bytes and end the file, and MUST hold exactly
`record_count` decision records.

**Which version a writer writes.** The reference writer writes format 7
when the log holds at least one perception record, and format 6 otherwise
(so a reader of format 6 reads every log that has no perception in it).
Formats 1 to 5 are no longer written; readers still read them.

### 1.2 Records

The record area is a sequence of records, each starting with a marker word:

| Marker | Bytes | Record | Formats |
|---|---|---|---|
| `0x52454344` | `RECD` | a decision call | 1 and later |
| `0x5245434d` | `RECM` | a decision call with each row's mode after it | 6 and later |
| `0x52454350` | `RECP` | a perception call, before the decision call it fed | 7 and later |

A marker a file's format does not have (a `RECM` in a format-5 file, a
`RECP` in a format-6 file, or any other word) MUST be refused ("record
marker missing").

**Decision record** (`RECD` and `RECM`):

| Words | Field |
|---|---|
| 1 | marker |
| 1 | `rows` (>= 1) |
| 1 | `row_stride`: raw floats per row as given to the call |
| 1 | `raw_len`: floats in `raw` |
| 2 | `state_version`, low word then high word |
| `raw_len` | `raw`: the call's raw rows (f32) |
| `rows * CW` | candidates, one row of `CW` words each (section 1.3) |
| `rows * 5` | `before`: the decisions the call started from |
| `rows * 5` | `after`: the decisions the call produced |
| `rows * 4` | `RECM` only: each row's mode after the call: `mode_id`, `mode_age_pulses`, `from_mode_id`, `transition` ([decision-math 3.3](decision-math-v3.md#33-mode-state-ektmodestate-32-bytes)) |
| 10 | the call's report |

A decision is 5 words: `verb_id`, `action_id`, `target_id`, `waypoint_id`,
`score` (f32). The report is 10 words: `rows_processed`, `rows_failed`,
`rows_no_legal`, `trace_count`, `used_gpu`, `reserved` (0),
`measured_cpu_ns` (low, high; written as 0 by engines after 1.0.0-rc.1, so the
same calls give the same bytes; readers ignore it), `state_version` (low,
high). A decision
record is `6 + raw_len + rows * (CW + 10 + M) + 10` words, `M` = 4 for
`RECM` and 0 for `RECD`. The engine writes `RECM` for calls recorded with
`ekt_replay_record_modes` (a brain with modes) and `RECD` for calls recorded
with `ekt_replay_record`.

**Perception record** (`RECP`, one `ekt_memory_perceive_recorded` call):

| Words | Field |
|---|---|
| 1 | marker `0x52454350` |
| 1 | `n`: inputs |
| 1 | `m`: noises |
| 1 | `first_row`: the decision row `inputs[0]` fed (`inputs[i]` fed row `first_row + i`), or `NO_ID` when the outputs fed no recorded row |
| 32 | the memory table's tuning, `EktMemoryConfig` ([perception-v1 2.1](perception-v1.md#21-ektmemoryconfig-32-words)) |
| 16 | the binding, `EktPerceptionBinding` ([perception-v1 2.5](perception-v1.md#25-ektperceptionbinding-16-words)) |
| `n * (186 + 56)` | per input: the input's memory row **before** the call (186 words, [perception-v1 2.6](perception-v1.md#26-memory-row-186-words)), then the input, `EktPerceiveInput` (56 words, [perception-v1 2.2](perception-v1.md#22-ektperceiveinput-56-words)) |
| `m * 8` | the noises, `EktNoiseEvent` ([perception-v1 2.4](perception-v1.md#24-ektnoiseevent-8-words)) |

A perception record is `4 + 32 + 16 + 242 n + 8 m` words. Every perception
record belongs to the next decision record in the area; several may precede
one decision record (applied in order). Perception records after the last
decision record belong to no call and are ignored. When the ring drops its
oldest record, a perception record goes like any other (it is not counted in
`dropped_before`).

### 1.3 Candidate rows by format

`CW` and the word layout depend on the file's format. Offsets are word
indexes into one row.

**Formats 5, 6 and 7** (`CW = 289`; the C struct `EktNpcCandidates` word for
word, [decision-math 3.1](decision-math-v3.md#31-candidate-row-ektnpccandidates-1156-bytes-289-words)):

| Words | Field |
|---|---|
| 0..8 | `npc_id`, `interrupt`, `trace_sample`, `goal_id`, `plan_step`, `goal_age_pulses`, `style_id`, `last_verb_id` |
| 8..40 | `target_ids[32]` |
| 40..72 | `target_scores[32]` (f32) |
| 72 | `target_mask` |
| 73..81 | `waypoint_ids[8]` |
| 81..89 | `waypoint_costs[8]` (f32) |
| 89 | `waypoint_mask` |
| 90 | `legal_count` |
| 91..155 | `legal_verbs[64]` |
| 155..283 | `target_features[128]` (f32; slot `t`, feature `k` at `t * 4 + k`) |
| 283 | `verb_age_pulses` |
| 284 | `prev_verb_id` |
| 285 | `variety_seed` |
| 286 | `mode_id` (format 5: reserved, 0) |
| 287 | `mode_age_pulses` (format 5: reserved, 0) |
| 288 | `reserved` (0) |

Formats 5 and 6 have the same row: format 5's three reserved words were
always 0, which is the initial mode of a fresh row, so a format-5 file reads
as a format-6 file without mode records.

**Format 4** (`CW = 285`, ABI 11): words 0..285 of format 5; a reader sets
`variety_seed`, the mode words and `reserved` to 0.

**Formats 1 and 2** (`CW = 91`) and **format 3** (`CW = 93`, ABI 10): 8
target slots and 16 legal verbs. A reader widens them; every field not
listed is its default (`target_ids`, scores, features 0; `legal_verbs`
`NO_ID`; `verb_age_pulses` 0; `prev_verb_id` `NO_ID`; `variety_seed` and the
mode words 0):

| Words | Field |
|---|---|
| 0..8 | as format 5 |
| 8..16 | `target_ids[0..8]` |
| 16..24 | `target_scores[0..8]` |
| 24 | `target_mask` (a reader keeps only bits 0..8) |
| 25..33 | `waypoint_ids[8]` |
| 33..41 | `waypoint_costs[8]` |
| 41 | `waypoint_mask` |
| 42 | `legal_count` |
| 43..59 | `legal_verbs[0..16]` |
| 59..91 | `target_features[0..32]` |
| 91, 92 | format 3 only: `verb_age_pulses`, `prev_verb_id` |

### 1.4 Re-deciding (the check)

`ekt_replay_check_file(path)` decodes the file and re-decides every decision
record, oldest first, with the embedded brain and adapter on a
single-threaded CPU thinker sized for the largest record (`max_trace = 0`).
For each decision record:

1. **Perception** (the `RECP` records before it, in order). Start from a
   copy of the record's `raw` and candidates. For each perception record:
   create a memory table with the record's tuning and `rows = 1 + max(input
   row)` fresh rows, overwrite each input's row with its stored memory words,
   run the perceive call ([perception-v1 3](perception-v1.md#3-a-perceive-call))
   with the stored inputs and noises, and, unless `first_row` is `NO_ID` or
   there are no inputs, write the outputs into the copies the way the game
   did: `write_features` and `write_target_features`
   ([perception-v1 4](perception-v1.md#4-writing-the-outputs)) for decision
   rows `first_row .. first_row + n` from memory rows `inputs[i].row`. A
   perception record that cannot be re-run (a bad tuning, rows past the
   decision call) counts as a difference at row 0. Then the first raw float
   whose bits differ from the recorded `raw` (its row is `index /
   row_stride`) and the first candidate row whose `target_features` bits
   differ are differences at those rows.
2. **The call**: starting from the record's `before`, with its
   `state_version`, the (re-written) `raw`, `row_stride` and candidates.
3. **Compare**: the record **matches** when every `after` decision is equal
   bit for bit (all 5 words), the report's `rows_processed`, `rows_failed`,
   `rows_no_legal` and `state_version` are equal (`trace_count`, `used_gpu`
   and the time are not compared), for a `RECM` record every row's mode
   state is equal (all 4 words), and step 1 found no difference. A call
   that the thinker refuses does not match.

The result (`EktReplayReport`):

| Field | Value |
|---|---|
| `records` | `record_count` |
| `rows` | the sum of every decision record's `rows` |
| `mismatched_records` | records that do not match |
| `first_mismatch_record` | index of the first, or `u32::MAX` |
| `first_mismatch_row` | in that record, the lowest row at which a decision, a mode state or a perception output differs; `u32::MAX` when none, or when the report differed |
| `dropped_before` | from the header |
| `wall_ns` | time taken (not part of the contract) |

`ekt_replay_digest_file` additionally returns the FNV-1a 64 digest of every
re-decided decision, oldest record first: start at `0xcbf29ce484222325`; for
each decision, for each of `verb_id`, `action_id`, `target_id`,
`waypoint_id` and the score's bits, for each of its 4 little-endian bytes
`b`: `h = (h ^ b) * 0x100000001b3` (wrapping). The vectors list this digest
of the stored `after` decisions (`reference.after_digest_fnv1a64`).

A file recorded under another `math_version` is not expected to match: the
version is in the file so that it says so instead of failing silently.

### 1.5 Compatibility rules

* Readers MUST read formats 1 to 7. Writers MUST write format 6 or 7 (section
  1.1) with the current `math_version`.
* A format change adds a version; the layout of an existing version never
  changes. A new candidate field takes a reserved word or is appended, and
  older formats read it as its default. A new record kind gets a new marker
  and a new format version.
* The embedded brain may be any binary brain format a reader accepts
  (section 2.4); a reader MUST accept the brains the formats it reads were
  written with.

## 2. Binary brain

The same brain as the text form, after composition and parsing, for
replays, offline jobs (training) and hot-swap staging. It is never the file
a person ships: `ekt_brain_load_file` refuses it on disk. Declared ranges
(brain-v1 section 11) are not stored.

### 2.1 Layout (format 15)

| Type | Field |
|---|---|
| u64 | magic `0x3130_4e52_4245_4155` (the bytes `UAEBRN01`) |
| u32 | `format_version` (9..=15; writers write 15) |
| u32 | `brain_version` |
| u32 | `schema_version` |
| u32 | `min_format` (1..=15) |
| u32 | `F`: feature count (1..=4096) |
| u32 | `A`: action count (1..=4096) |
| u32 | `L`: layer count (1..=6; text brains have 1) |
| u32 | `S`: style count (1..=8) |
| u32 | `waypoint_slots` (1..=8) |
| f32 | `confidence_threshold` (0..=1) |
| u32 | `safe_action` id (< A) |
| u32 | `survive_action` id (< A) |
| f32 | `switch_cost` (finite, >= 0) |
| u32 | `TF`: target feature count (0..=4) |
| u32 | `G`: goal count (0..=64) |
| u32 | `interrupt_goal` (< G, or `NO_ID`) |
| f32 | `goal_weight` (0..=1e6) |
| f32 | `plan_bonus` (0..=1e6) |
| u32 | `plan_len` (1..=8) |
| u32 | `C`: derived column count (0..=64, `F + C <= 4096`) |
| name[F] | feature names |
| name[A] | action names |
| name[TF] | target feature names |
| column[C] | derived columns: `u32 feature`, curve (`u32 tag`, `u32 n`, `f32 params[n]`), `u32 times` (`NO_ID` = none) |
| u32[L] | each layer's output width; the last MUST equal `A` |
| f32[A * TF] | default-style target weights, action-major (`[a * TF + k]`) |
| goal[G] | `name`, `f32 bias`, `f32 weights[F + C]`, `f32 advance[A]`, `f32 target_weights[TF]`, `u32 plan[8]` (steps then `NO_ID`), `f32 complete_at`, `u32 deadline` |
| [A] | per action: `u32 has_switch_cost` (0 or 1), `f32 switch_cost`, `f32 keep_bonus` |
| u32 | consider count (0..=256) |
| [..] | per consider: `u32 action`, `u32 feature`, curve |
| [A] | per action: `u32 min_commit`, `u32 cooldown` (<= 1000000) |
| u32 | target curve count (<= `A * 4`) |
| [..] | per target curve: `u32 action`, `u32 target_feature`, curve |
| u32 | event count (0..=64), then name[events] |
| u32 | remember count (0..=256) |
| [..] | per remember: `u32 action`, `u32 event`, `f32 weight`, `u32 fade` (0 or 1) |
| u32 | `variety` (1..=8) |
| u32 | `scoring`: 0 utility, 1 considerations (format 14) |
| f32 | `temperature` (0..=1e6; 0 under utility) (format 14) |
| u32 | `MD`: mode count (0..=32) (format 15) |
| mode[MD] | `name`, `u32 min_stay` (<= 1000000), `u32 style` (< S, or `NO_ID` = the row's own), `u32 has_legal` (0 or 1), then if 1 `u32 legal[A]` (each 0 or 1, at least one 1), `u32 bias_count` (<= A), then per bias `u32 action` (< A), `f32 bias` (finite, magnitude <= 1e6; one per action) (format 15) |
| u32 | `TR`: transition count (0..=256; 0 when `MD` is 0) (format 15) |
| transition[TR] | `u32 from` (< MD, or `NO_ID` for `*`), `u32 to` (< MD, != from), `u32 after` (<= 1000000), `u32 condition_count` (<= 8), then per condition `u32 kind` (0 feature, 1 `interrupt`, 2 `not interrupt`), `u32 feature` (< F for kind 0), `u32 op` (0 `<`, 1 `<=`, 2 `>`, 3 `>=`), `f32 value` (finite for kind 0); kinds 1 and 2 write 0 in the last three words, and a reader ignores them (format 15) |
| name[S] | style names |
| u32 | `interrupt_style` (< S, or `NO_ID`) |
| f32[(S-1) * A * TF] | target weights of styles 1.., each `A * TF` |
| f32[S * P] | weights: the default style's `P` values, then each further style's `P` |

**Curve** encoding: `u32 tag`, `u32 n` (<= 16), then `n` f32 parameters.
Tags: 0 clamp (`lo`, `hi`; n = 2), 1 step (`at`; 1), 2 logistic (`mid`, `k`;
2), 3 points (`x0, y0, x1, y1, ...`; n even, 4..=16). In a derived column
only, tag `0xFFFFFFFF` with `n = 0` means "no curve" (a `times`-only
column).

**Weights.** For one style the `P` values are `W_0, b_0, W_1, b_1, ...,
W_{L-1}, b_{L-1}`, where layer `l` has `in_l` inputs (`in_0 = F + C`, then
the previous layer's width) and `out_l` outputs, `W_l` is `in_l * out_l`
values row-major by input (`W_l[i * out_l + o]`) and `b_l` is `out_l`
values. The weights area is everything after the style target weights: its
byte length MUST be a multiple of 4, its value count a multiple of `S`, and
`P` MUST match the layer shapes. Under considerations scoring the layer
bias `b_0` of each style holds the actions' `weight`s.

### 2.2 Validation

A reader MUST apply the same rules as the text loader where they apply:
every count and id range in the table; feature and action names non-empty,
at most 256 bytes, no whitespace, none of `, = [ ] #`, no `->`, distinct;
target feature, goal, style and mode names plain (letters, digits, `_ - .`)
and distinct; event names distinct; curve parameters valid (finite,
magnitude <= 1e6, `lo < hi`, `k != 0`, points strictly increasing); every
weight finite (layer weights and biases have no magnitude limit: a trained
brain may exceed the text form's 1e6); target weights of every style, goal
values, per-action `switch_cost` and `keep_bonus`, and `remember` weights
finite with magnitude <= 1e6 (per-action `switch_cost` and `keep_bonus` >=
0); the global `switch_cost` finite and >= 0; `complete_at` in `(0, 1e6]`;
plan steps `< A` followed only by `NO_ID`; a derived column names features
`< F`, has a curve or a `times`, and is not repeated; considers name an
action and a feature `< F`; at most one target curve per (action, target
feature); remember lines name an action and an event and are not repeated
per (action, event).

Scoring (format 14): `temperature` finite in `0..=1e6`, and 0 under
utility. A considerations brain MUST have one layer, no non-zero feature
weight in any style, every style's layer bias (the weights) finite in
`0..=1e6`, every style's target weights equal to the default style's, and
every default target weight 0 or 1, 1 exactly when the (action, target
feature) has a target curve.

Modes (format 15): a mode's legal list has `A` entries with at least one
1; a mode's `style` names a style or is `NO_ID`; a mode biases a verb at most
once; a transition names existing modes (`from != to`), a feature `< F` and
a finite value in a feature condition; transitions need modes. Duplicate
transitions are refused by the text loader only.

### 2.3 Text and binary are the same brain

`from_bytes(to_bytes(b)) == b` for every brain (brain equality ignores the
declared ranges), and a text brain's decisions do not depend on which form
it was loaded from (`think/binary-twin-*`). The text form of a binary brain
exists only for a single layer (section 17 of [brain-v1](brain-v1.md)).

### 2.4 Older binary formats

Readers MUST read formats 9 to 15 (`Brain::from_bytes`); each lacks the
fields added after it, which read as their defaults:

| Format | Lacks |
|---|---|
| 14 | the modes (`MD` and `TR` are absent: no modes) |
| 13 | the above, and `scoring` and `temperature` (utility, 0) |
| 12 | the above, and `times` in derived columns (the `u32 times` word is absent; tag `0xFFFFFFFF` is invalid) |
| 11 | the above, and `variety` (1) |
| 10 | the above, and events and `remember` lines (the two counts are absent) |
| 9 | the above, and `min_commit` / `cooldown` and target curves (the per-action pair and the target curve count are absent) |

Formats below 9 are not read. A format above 15 is refused.

## Revision history

| Revision | Suite | Changes |
|---|---|---|
| 1 | 1.0.0 | `replay-v5.md`: replay formats 1 to 5, binary brain formats 9 to 13. |
| 2 | 2.0.0 | Replay formats 6 (`RECM` mode records; the candidate row's reserved words become `mode_id`, `mode_age_pulses`) and 7 (`RECP` perception records and their re-run); which version a writer writes; the digest of `ekt_replay_digest_file`. Binary brain formats 14 (scoring, temperature) and 15 (modes, transitions). |
