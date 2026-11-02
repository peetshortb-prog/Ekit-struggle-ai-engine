# Ekit replay file (format 5) and binary brain (format 13)

Status: normative. Reference: `ekit-core` `replay.rs` (`ReplayLog`,
`ReplayFile`), `brain.rs` (`Brain::to_bytes`, `Brain::from_bytes`),
`curve.rs` (`encode`, `decode`). Conformance vectors: `replay/*`,
`brain_binary/*`, `think/mlp-binary`, `think/binary-twin-*`,
`brain_reject/binary-*`.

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
decision calls of one brain + adapter pair, enough to re-decide every call
anywhere and compare bit for bit. The engine records calls into a fixed ring
of `u32` words (allocated once; the oldest records go when it is full) and
writes the file off the game's pulse.

### 1.1 Header

| Offset | Type | Field |
|---|---|---|
| 0 | u64 | magic `0x314c504552454155` (the bytes `UAEREPL1`) |
| 8 | u32 | `format_version`, 1 to 5; writers write 5 |
| 12 | u32 | `math_version` (formats 2 to 5 only): the decision math the calls were decided with ([decision-math](decision-math-v3.md), now 3) |
| h | u32 | `brain_len` |
| h+4 | u32 | `adapter_len` |
| h+8 | u32 | `record_count` |
| h+12 | u32 | `dropped_before`: records the ring dropped before the file was written (saturated at `u32::MAX`) |
| h+16 | u32 | `record_words`: the length of the record area in `u32` words |
| h+20 | bytes | `brain`: `brain_len` bytes, a binary brain (section 2) |
| | bytes | `adapter`: `adapter_len` bytes of UTF-8, the adapter's text (as `ObservationAdapter::to_text` writes it), checked against the brain |
| | u32[] | `record_words` words of records, oldest first |

`h` is 16 for formats 2 to 5 and 12 for format 1 (which has no
`math_version`; it reads as math version 1). A file MUST be at least 32
bytes, and at least 36 for formats 2 to 5. The record area MUST be exactly
`4 * record_words` bytes and end the file, and MUST hold exactly
`record_count` records.

### 1.2 Record

| Words | Field |
|---|---|
| 1 | marker `0x52454344` |
| 1 | `rows` (>= 1) |
| 1 | `row_stride`: raw floats per row as given to the call |
| 1 | `raw_len`: floats in `raw` |
| 2 | `state_version`, low word then high word |
| `raw_len` | `raw`: the call's raw rows (f32) |
| `rows * CW` | candidates, one row of `CW` words each (section 1.3) |
| `rows * 5` | `before`: the decisions the call started from |
| `rows * 5` | `after`: the decisions the call produced |
| 10 | the call's report |

A decision is 5 words: `verb_id`, `action_id`, `target_id`, `waypoint_id`,
`score` (f32). The report is 10 words: `rows_processed`, `rows_failed`,
`rows_no_legal`, `trace_count`, `used_gpu`, `reserved` (0),
`measured_cpu_ns` (low, high), `state_version` (low, high). A record is
`6 + raw_len + rows * (CW + 10) + 10` words.

### 1.3 Candidate rows by format

`CW` and the word layout depend on the file's format. Offsets are word
indexes into one row.

**Format 5** (`CW = 289`, ABI 12; the C struct `EktNpcCandidates` word for
word):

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
| 286..289 | `reserved[3]` (0) |

**Format 4** (`CW = 285`, ABI 11): words 0..285 of format 5; a reader sets
`variety_seed` and `reserved` to 0.

**Formats 1 and 2** (`CW = 91`) and **format 3** (`CW = 93`, ABI 10): 8
target slots and 16 legal verbs. A reader widens them; every field not
listed is its default (`target_ids`, scores, features 0; `legal_verbs`
`NO_ID`; `verb_age_pulses` 0; `prev_verb_id` `NO_ID`; `variety_seed` 0):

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

`ekt_replay_check_file(path)` decodes the file and re-decides every record,
oldest first, with the embedded brain and adapter on a single-threaded
CPU thinker sized for the largest record (`max_trace = 0`): each call
starts from the record's `before` and uses its `state_version`, `raw`,
`row_stride` and candidates. A record **matches** when every `after`
decision is equal bit for bit (all 5 words) and the report's
`rows_processed`, `rows_failed`, `rows_no_legal` and `state_version` are
equal (`trace_count`, `used_gpu` and the time are not compared). A call that
the thinker refuses does not match. The result (`EktReplayReport`):

| Field | Value |
|---|---|
| `records` | `record_count` |
| `rows` | the sum of every record's `rows` |
| `mismatched_records` | records that do not match |
| `first_mismatch_record` | index of the first, or `u32::MAX` |
| `first_mismatch_row` | the first row whose decision differs in that record; `u32::MAX` when none, or when the report differed |
| `dropped_before` | from the header |
| `wall_ns` | time taken (not part of the contract) |

A file recorded under another `math_version` is not expected to match: the
version is in the file so that it says so instead of failing silently.

### 1.5 Compatibility rules

* Readers MUST read formats 1 to 5. Writers MUST write format 5 with the
  current `math_version`.
* A format change adds a version; the layout of an existing version never
  changes. A new candidate field is appended, and older formats read it as
  its default.
* The embedded brain may be any binary brain format a reader accepts
  (section 2.4); a reader MUST accept the brains the formats it reads were
  written with.

## 2. Binary brain

The same brain as the text form, after composition and parsing, for
replays, offline jobs (training) and hot-swap staging. It is never the file
a person ships: `ekt_brain_load_file` refuses it on disk.

### 2.1 Layout (format 13)

| Type | Field |
|---|---|
| u64 | magic `0x3130_4e52_4245_4155` (the bytes `UAEBRN01`) |
| u32 | `format_version` (9..=13; writers write 13) |
| u32 | `brain_version` |
| u32 | `schema_version` |
| u32 | `min_format` (1..=13) |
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
`P` MUST match the layer shapes.

### 2.2 Validation

A reader MUST apply the same rules as the text loader where they apply:
every count and id range in the table; feature and action names non-empty,
at most 256 bytes, no whitespace, none of `, = [ ] #`, no `->`, distinct;
target feature, goal and style names plain (letters, digits, `_ - .`) and
distinct; event names distinct; curve parameters valid (finite, magnitude
<= 1e6, `lo < hi`, `k != 0`, points strictly increasing); every weight
finite (layer weights and biases have no magnitude limit: a trained brain
may exceed the text form's 1e6); target weights of every style, goal
values, per-action `switch_cost` and `keep_bonus`, and `remember` weights
finite with magnitude <= 1e6 (per-action `switch_cost` and `keep_bonus` >=
0); the global `switch_cost` finite and >= 0; `complete_at` in `(0, 1e6]`; plan
steps `< A` followed only by `NO_ID`; a derived column names features `< F`,
has a curve or a `times`, and is not repeated; considers name an action and
a feature `< F`; at most one target curve per (action, target feature);
remember lines name an action and an event and are not repeated per
(action, event).

### 2.3 Text and binary are the same brain

`from_bytes(to_bytes(b)) == b` for every brain, and a text brain's
decisions do not depend on which form it was loaded from
(`think/binary-twin-*`). The text form of a binary brain exists only for a
single layer (section 14 of [brain-v1](brain-v1.md)).

### 2.4 Older binary formats

Readers MUST read formats 9 to 13 (`Brain::from_bytes`); each lacks the
fields added after it, which read as their defaults:

| Format | Lacks |
|---|---|
| 12 | `times` in derived columns (the `u32 times` word is absent; tag `0xFFFFFFFF` is invalid) |
| 11 | the above, and `variety` (1) |
| 10 | the above, and events and `remember` lines (the two counts are absent) |
| 9 | the above, and `min_commit` / `cooldown` and target curves (the per-action pair and the target curve count are absent) |

Formats below 9 are not read. A format above 13 is refused.
