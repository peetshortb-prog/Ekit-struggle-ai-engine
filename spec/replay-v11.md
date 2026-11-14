# Fatelock replay file (format 11) and binary brain (format 18)

Status: normative. Document revision 3 (revision history at the end; this
document continues `replay-v7.md`, which stays as the format-7 document of
revision 2). Reference: `ekit-core` `replay.rs` (`ReplayLog`, `ReplayFile`,
`trim_replay`), `brain.rs` (`Brain::to_bytes`, `Brain::from_bytes`),
`curve.rs` (`encode`, `decode`), `perception.rs` (the words of a perception
record), `life.rs` (`LifeTable::row_words`), `coord.rs` (`Coordination`,
`SquadRow`), `routine.rs` (`Routine::write`, `Routine::read`, `RoutineRow`,
`OrderSlot`), `plan.rs` (`PlanDef`). Conformance vectors: `replay/*`
(formats 1 to 7), `brain_binary/*`, `think/mlp-binary`,
`think/binary-twin-*`, `brain_reject/binary-*`. The vector generator's own
encoder of the format-7 layouts is checked against the engine's writer byte
for byte (`the_spec_replay_encoder_writes_what_the_engine_writes`). The
suite (2.6.0) has no vector of replay formats 8 to 11 or of a non-empty
format 16, 17 or 18 section; the engine's golden replays
(`crates/ekit-core/tests/golden/*.ekreplay`) exercise them.

Later formats are addenda to this document: replay format 12
([replay-v12.md](replay-v12.md)) and 13 ([replay-v13.md](replay-v13.md)),
and binary brain format 19, which adds a source map after the planner
section ([brain-v1.md](brain-v1.md) section 18.2). The reference engine
today writes binary brain format 19, so the binary brains in the suite's
vectors are format 19.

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
mode after the call; since format 7, the perception calls that fed them;
since format 8, life-path calls with every touched resident's state and the
life events between calls; since format 9, squad calls; since format 10,
routine calls), enough to re-decide every call anywhere and compare bit for
bit. The engine records calls into a fixed ring of `u32` words (allocated
once; the oldest records go when it is full) and writes the file off the
game's pulse.

### 1.1 Header

| Offset | Type | Field |
|---|---|---|
| 0 | u64 | magic `0x314c504552454155` (the bytes `UAEREPL1`) |
| 8 | u32 | `format_version`, 1 to 11 |
| 12 | u32 | `math_version` (formats 2 to 11 only): the decision math the calls were decided with ([decision-math](decision-math-v3.md), now 3) |
| h | u32 | `brain_len` |
| h+4 | u32 | `adapter_len` |
| h+8 | u32 | `record_count`: decision records (section 1.2: `RECD`, `RECM`, `RECL`, `RECS`, `RECR`; perception records and life events are not counted) |
| h+12 | u32 | `dropped_before`: decision records the ring dropped before the file was written (saturated at `u32::MAX`) |
| h+16 | u32 | `record_words`: the length of the record area in `u32` words |
| h+20 | bytes | `brain`: `brain_len` bytes, a binary brain (section 2) |
| | bytes | `adapter`: `adapter_len` bytes of UTF-8, the adapter's text (as `ObservationAdapter::to_text` writes it), checked against the brain |
| | u32[] | `record_words` words of records, oldest first |

`h` is 16 for formats 2 to 11 and 12 for format 1 (which has no
`math_version`; it reads as math version 1). A file MUST be at least 32
bytes, and at least 36 for formats 2 to 11. The record area MUST be exactly
`4 * record_words` bytes and end the file, and MUST hold exactly
`record_count` decision records.

**Which version a writer writes.** The reference writer writes the lowest
format that holds every record in the log:

| The log holds | Format written |
|---|---|
| a life record or a life event | 11 |
| otherwise, a routine record | 10 |
| otherwise, a squad record | 9 |
| otherwise, a perception record | 7 |
| otherwise | 6 |

So a reader of an older format reads every log that has none of the newer
records. Formats 1 to 5 and 8 are no longer written (format 8 life records
are written as format 11); readers still read them.

### 1.2 Records

The record area is a sequence of records, each starting with a marker word:

| Marker | Bytes | Record | Formats |
|---|---|---|---|
| `0x52454344` | `RECD` | a decision call | 1 and later |
| `0x5245434d` | `RECM` | a decision call with each row's mode after it | 6 and later |
| `0x52454350` | `RECP` | a perception call, before the decision call it fed | 7 and later |
| `0x5245434c` | `RECL` | a decision call on the life path (`ekt_thinker_think_life`) | 8 and later |
| `0x5245434f` | `RECO` | a life event between calls | 8 and later |
| `0x52454353` | `RECS` | a squad call (`ekt_thinker_think_squad`) | 9 and later |
| `0x52454352` | `RECR` | a routine call (`ekt_thinker_think_routine`) | 10 and later |

A marker a file's format does not have (a `RECM` in a format-5 file, a
`RECS` in a format-8 file, or any other word) MUST be refused ("record
marker missing").

Every record below starts with the same 6-word **call header** and ends with
the same 10-word **report**, and between them stores `raw`, the candidate
rows and the decisions in the same order:

| Words | Field |
|---|---|
| 1 | marker |
| 1 | `rows` (>= 1) |
| 1 | `row_stride`: raw floats per row as given to the call |
| 1 | `raw_len`: floats in `raw` |
| 2 | `state_version`, low word then high word |

A decision is 5 words: `verb_id`, `action_id`, `target_id`, `waypoint_id`,
`score` (f32). The report is 10 words: `rows_processed`, `rows_failed`,
`rows_no_legal`, `trace_count`, `used_gpu`, `reserved` (0),
`measured_cpu_ns` (low, high), `state_version` (low, high). A mode state is 4
words: `mode_id`, `mode_age_pulses`, `from_mode_id`, `transition`
([decision-math 3.3](decision-math-v3.md#33-mode-state-ektmodestate-32-bytes)).
`CW` is the candidate row's width (section 1.3).

**Decision record** (`RECD` and `RECM`):

| Words | Field |
|---|---|
| 6 | call header |
| `raw_len` | `raw`: the call's raw rows (f32) |
| `rows * CW` | candidates, one row of `CW` words each (section 1.3) |
| `rows * 5` | `before`: the decisions the call started from |
| `rows * 5` | `after`: the decisions the call produced |
| `rows * 4` | `RECM` only: each row's mode state after the call |
| 10 | the call's report |

A decision record is `6 + raw_len + rows * (CW + 10 + M) + 10` words, `M` = 4
for `RECM` and 0 for `RECD`. The engine writes `RECM` for calls recorded with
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

A perception record is `4 + 32 + 16 + 242 n + 8 m` words. A reader refuses a
memory row no perceive call can produce (perception-v1 2.6).

**Life record** (`RECL`, one `ekt_replay_record_life` call):

| Words | Field |
|---|---|
| 6 | call header |
| 1 | `flags`: bit 0 set = mode states follow the decisions; every other bit MUST be 0 |
| 2 | `pulse`: the game's pulse the call was made with, low word then high word |
| 1 | format 11 only: `plan_budget`, the planner node budget the call ran with (`ekt_replay_set_planner_budget`; 0 = none) |
| `raw_len` | `raw` |
| `rows * CW` | candidates |
| `rows * 5` | `before` |
| `rows * 5` | `after` |
| `rows * 4` | if `flags` bit 0: each row's mode state after the call |
| `rows` | `residents`: each row's resident index in the game's life table |
| `rows * LW` | each row's resident state **before** the call (section 1.4) |
| `rows * LW` | each row's resident state **after** the call |
| 10 | the call's report |

`LW` is 45 in format 11 and 34 in formats 8 to 10. A life record is `9 +
raw_len + rows * (CW + 10 + M + 1 + 2 LW) + 10` words in formats 8 to 10 and
one word more (`plan_budget`) in format 11; `M` is 4 with modes, else 0. A
resident may appear in several rows of one record; each row carries its
state.

**Life event** (`RECO`, one `ekt_life_push_event_recorded`,
`ekt_life_clear_recorded` or `ekt_life_set_facts_recorded` call):

| Words | Field |
|---|---|
| 1 | marker `0x5245434f` |
| 1 | `op`: 1 remember, 2 forget, 3 set facts (format 11) |
| 1 | `resident` |
| 1 | op 1: the event id; op 2: 0; op 3: the facts' low word |
| 1 | op 3 only: the facts' high word |

A life event is 4 words (5 for op 3). Any other `op`, and op 3 in a format 8
to 10 file, MUST be refused ("unknown life event").

**Squad record** (`RECS`, one `ekt_replay_record_squad` call):

| Words | Field |
|---|---|
| 6 | call header |
| `raw_len` | `raw` |
| `rows * CW` | candidates |
| `rows * 5` | `before` |
| `rows * 5` | `after` |
| `rows * 6` | each row's squad state **before** the call |
| `rows * 6` | each row's squad state **after** the call |
| 10 | the call's report |

A squad state is the first 6 words of `EktSquadRow`: `squad_id`, `role_id`,
`role_age_pulses`, `token_id`, `target_id`, `target_age_pulses`. Its two
reserved words are not stored and read as 0. A squad record is `6 + raw_len
+ rows * (CW + 22) + 10` words.

**Routine record** (`RECR`, one `ekt_replay_record_routine` call):

| Words | Field |
|---|---|
| 6 | call header |
| 2 | `pulse`, low word then high word |
| 1 | `groups`: slots of the order board stored below (0 = the call had no board) |
| `raw_len` | `raw` |
| `rows * CW` | candidates |
| `rows * 5` | `before` |
| `rows * 5` | `after` |
| `rows * 4` | each row's mode state after the call (always present) |
| `rows * 20` | each row's `EktRoutineRow` **before** the call (`rows_in`) |
| `rows * 20` | each row's `EktRoutineRow` **after** the call (`rows_out`) |
| `groups * 8` | the order board when the call started, slot by slot (`EktOrderSlot`) |
| 10 | the call's report |

A routine record is `9 + raw_len + rows * (CW + 54) + 8 groups + 10` words.
`EktRoutineRow` (20 words, all stored, reserved words included):
`needs[8]` (f32), `group_id`, `lead_group_id`, `block_id`, `order_code`,
`order_issuer`, `order_ignored`, `issued_code`, `reserved[5]`.
`EktOrderSlot` (8 words): `order_code`, `priority`, `issuer`, `reserved`,
`issued_pulse` (low, high), `expires_pulse` (low, high).

**Grouping.** Perception records and life events belong to the next
decision record (any of `RECD`, `RECM`, `RECL`, `RECS`, `RECR`) in the area;
several may precede one decision record (applied in order). Records after
the last decision record belong to no call and are ignored. When the ring
drops its oldest record, a perception record or life event goes like any
other; only decision records are counted in `dropped_before`.

### 1.3 Candidate rows by format

`CW` and the word layout depend on the file's format. Offsets are word
indexes into one row.

**Formats 5 to 11** (`CW = 289`; the C struct `EktNpcCandidates` word for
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
as a format-6 file without mode records. Formats 7 to 11 did not change the
row.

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

### 1.4 Resident state words

A life record stores each resident's whole state (`ekt_life_*` table row,
`LifeTable::row_words`) as `LW` words, so a call re-decides from the record
alone. Offsets are word indexes; `u64` values are low word then high word.

| Words | Field |
|---|---|
| 0 | `goal_id` (`NO_ID` = none) |
| 1 | `goal_target_id` |
| 2..10 | `plan[8]` (verb ids, `NO_ID` after the last step) |
| 10 | `plan_step` |
| 11 | `progress` (f32) |
| 12 | `pulses_on_goal` |
| 13..15 | `deadline_pulse` (u64; `u64::MAX` = none) |
| 15 | `interrupted` (0 or 1) |
| 16..23 | the goal saved by an interrupt: `goal`, `target`, `step`, `progress` (f32), `pulses`, `left` (u64, pulses it had left; `u64::MAX` = no deadline) |
| 23..31 | the event ring as stored (8 event ids, not rotated) |
| 31 | `memory_len` (0..=8) |
| 32 | `memory_head`: the ring slot the next event goes to (0..=7) |
| 33 | what the last goal pass did: 0 nothing, 1 picked, 2 deadline, 3 interrupted, 4 resumed |
| 34..36 | format 11: `facts` (u64), the facts the game last reported (`ekt_life_set_facts`) |
| 36..38 | format 11: `plan_facts` (u64), the facts the current plan (or the last failed search) started from |
| 38 | format 11: plan status: 0 none, 1 ready, 2 pending (deferred by the node budget), 3 failed |
| 39 | format 11: why the plan was last made: 0 none, 1 goal set, 2 next step's `pre` failed, 3 a fact the plan read changed |
| 40 | format 11: 1 when the last search hit the `plan_nodes` cap, else 0 |
| 41 | format 11: the last search's plan cost (f32) |
| 42 | format 11: nodes the last search expanded |
| 43..45 | format 11: the pulse of the last search (u64) |

A state no table can hold (`memory_len` above 8, `memory_head` above 7,
`interrupted` above 1, a goal-pass word above 4, and in format 11 a plan
status above 3, a why above 3 or a cap flag above 1) does not make the file
unreadable: the record's call cannot be set up, so it does not match
(section 1.5). Words 38..45 other than these are diagnostics: they feed
traces and `explain`, not decisions, but are compared like the rest.
Formats 8 to 10 store words 0..34 only; a reader sets words 34..45 to 0 (no
planner state). The layout is versioned with the replay format; the engine
otherwise treats it as opaque.

### 1.5 Re-deciding (the check)

`ekt_replay_check_file(path)` decodes the file and re-decides every decision
record, oldest first, with the embedded brain and adapter on a
single-threaded CPU thinker sized for the largest record (`max_trace = 0`).
For each decision record:

1. **Life events** (the `RECO` records before it, in order) are applied to
   the forward life states (step 5); they do not change the call.
2. **Perception** (the `RECP` records before it, in order). Start from a
   copy of the record's `raw` and candidates. For each perception record:
   create a memory table with the record's tuning and one row per input,
   input `i` in row `i` with its stored memory words, run the perceive call
   ([perception-v1 3](perception-v1.md#3-a-perceive-call)) with the stored
   inputs and noises, and, unless `first_row` is `NO_ID` or there are no
   inputs, write the outputs into the copies the way the game did:
   `write_features` and `write_target_features`
   ([perception-v1 4](perception-v1.md#4-writing-the-outputs)) for decision
   rows `first_row .. first_row + n` from those memory rows. A perception
   record that cannot be re-run (a bad tuning, rows past the decision call)
   counts as a difference at row 0. Then the first raw float whose bits
   differ from the recorded `raw` (its row is `index / row_stride`) and the
   first candidate row whose `target_features` bits differ are differences
   at those rows.
3. **The call**, starting from the record's `before`, with its
   `state_version`, the (re-written) `raw`, `row_stride` and candidates:
   * `RECD`, `RECM`: `ekt_thinker_think_cpu`.
   * `RECL`: build a life table with one resident per distinct resident
     index of the record (in order of first appearance), each set from the
     first row's stored state before; set the thinker's planner node budget
     to `plan_budget` (0 in formats 8 to 10); run `ekt_thinker_think_life`
     with `pulse`, each row mapped to its resident.
   * `RECS`: `ekt_thinker_think_squad` with each row's stored squad state
     before (reserved words 0).
   * `RECR`: when `groups > 0`, an order board of `groups` slots set to the
     stored slots, else no board; `ekt_thinker_think_routine` with `pulse`,
     the board and `rows_in`.
4. **Compare**: the record **matches** when every `after` decision is equal
   bit for bit (all 5 words), the report's `rows_processed`, `rows_failed`,
   `rows_no_legal` and `state_version` are equal (`trace_count`, `used_gpu`
   and the time are not compared), and, where the record stores them, every
   row's mode state (4 words), every row's squad state after (6 words),
   every row's routine row after (all 20 words) and every row's resident
   state after (all `LW` words, widened to 45) are equal, and step 2 found
   no difference. A call that the thinker refuses does not match.
5. **Life forward** (life records only, not part of matching): the replay
   keeps each resident's state after the last life record that held it,
   applies the life events to it, and counts a life record whose stored
   state before differs from that state for a resident it already knows
   (`unrecorded_life_records`): the game changed the table without
   recording it, or calls are missing. It then takes the record's stored
   states after.

The result (`EktReplayReport`):

| Field | Value |
|---|---|
| `records` | `record_count` |
| `rows` | the sum of every decision record's `rows` |
| `mismatched_records` | records that do not match |
| `first_mismatch_record` | index of the first, or `u32::MAX` |
| `first_mismatch_row` | in that record, the lowest row at which a decision, a mode, squad, routine or resident state, or a perception output differs; `u32::MAX` when none, or when the report differed |
| `dropped_before` | from the header |
| `wall_ns` | time taken (not part of the contract) |
| `first_mismatch_kind` | what differed at that row: 0 nothing, 1 decision, 2 report (the call's counts or `state_version`, or a refused call), 3 mode, 4 perception, 5 resident, 6 squad, 7 routine |
| `life_records` | life records in the file |
| `unrecorded_life_records` | step 5's count |
| `first_unrecorded_life_record` | index of the first, or `u32::MAX` |
| `reserved_tail[4]` | 0 |

`ekt_replay_digest_file` additionally returns the FNV-1a 64 digest of every
re-decided decision, oldest record first: start at `0xcbf29ce484222325`; for
each decision, for each of `verb_id`, `action_id`, `target_id`,
`waypoint_id` and the score's bits, for each of its 4 little-endian bytes
`b`: `h = (h ^ b) * 0x100000001b3` (wrapping). After the decisions of a life
record whose call ran, the digest also takes the 8 little-endian bytes of
the life hash (`ekt_life_hash`, seed 0, [aihash-v1 3](aihash-v1.md#3-the-life-table-ekt_life_hash))
of the step-3 table after the call. Files without life records digest as
the format-7 digest did. The vectors list this digest of the stored `after`
decisions (`reference.after_digest_fnv1a64`).

The life hash of the reference engine adds, for a resident with planner
state (non-zero `facts` or `plan_facts`, or a non-zero plan status), three
words after its 17: `facts`, `plan_facts` and the plan status (as a `u64`);
a resident without planner state hashes as aihash-v1 section 3 says.

A file recorded under another `math_version` is not expected to match: the
version is in the file so that it says so instead of failing silently.

**Trimming.** `ekt_replay_write_last` (`trim_replay`) writes a file with
only the last `k` decision records and the perception records and life
events grouped with them: the header's `record_count` becomes `k`,
`dropped_before` grows by the records left out (saturated), and
`record_words` is the kept area. The result is a valid file of the same
format; each kept record re-decides as it did in the whole file, since a
life record carries the states it starts from.

### 1.6 Compatibility rules

* Readers MUST read formats 1 to 11. Writers MUST write format 6, 7, 9, 10
  or 11 as section 1.1 says, with the current `math_version`.
* A format change adds a version; the layout of an existing version never
  changes. A new candidate field takes a reserved word or is appended, and
  older formats read it as its default. A new record kind gets a new marker
  and a new format version. A record kind whose layout grows (the life
  record in format 11) keeps its marker, and readers pick the layout by the
  file's format.
* The embedded brain may be any binary brain format a reader accepts
  (section 2.4); a reader MUST accept the brains the formats it reads were
  written with (format 8 files were written with brain format 15, 9 with
  16, 10 with 17, 11 with 18).

## 2. Binary brain

The same brain as the text form, after composition and parsing, for
replays, offline jobs (training) and hot-swap staging. It is never the file
a person ships: `ekt_brain_load_file` refuses it on disk. Declared ranges
(brain-v1 section 11) are not stored.

### 2.1 Layout (format 18)

| Type | Field |
|---|---|
| u64 | magic `0x3130_4e52_4245_4155` (the bytes `UAEBRN01`) |
| u32 | `format_version` (9..=18; writers write 18) |
| u32 | `brain_version` |
| u32 | `schema_version` |
| u32 | `min_format` (1..=18) |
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
| transition[TR] | `u32 from` (< MD, or `NO_ID` for `*`), `u32 to` (< MD, != from), `u32 after` (<= 1000000), `u32 condition_count` (<= 8), then per condition a **condition** (below) (format 15) |
| squad | the squad section (section 2.2) (format 16) |
| routine | the routine section (section 2.3) (format 17) |
| planner | the planner section (section 2.4) (format 18) |
| name[S] | style names |
| u32 | `interrupt_style` (< S, or `NO_ID`) |
| f32[(S-1) * A * TF] | target weights of styles 1.., each `A * TF` |
| f32[S * P] | weights: the default style's `P` values, then each further style's `P` |

**Curve** encoding: `u32 tag`, `u32 n` (<= 16), then `n` f32 parameters.
Tags: 0 clamp (`lo`, `hi`; n = 2), 1 step (`at`; 1), 2 logistic (`mid`, `k`;
2), 3 points (`x0, y0, x1, y1, ...`; n even, 4..=16). In a derived column
only, tag `0xFFFFFFFF` with `n = 0` means "no curve" (a `times`-only
column).

**Condition** encoding (transitions, `ignore_orders`): `u32 kind` (0
feature, 1 `interrupt`, 2 `not interrupt`), `u32 feature` (< F for kind 0),
`u32 op` (0 `<`, 1 `<=`, 2 `>`, 3 `>=`), `f32 value` (finite for kind 0);
kinds 1 and 2 write 0 in the last three words, and a reader ignores them.

**Effect** encoding (schedule blocks, order rules): `u32 has_legal` (0 or
1), then if 1 `u32 legal[A]` (each 0 or 1, at least one 1), `u32 bias_count`
(<= A), then per bias `u32 action` (< A), `f32 bias` (finite, magnitude <=
1e6; one per action).

**Weights.** For one style the `P` values are `W_0, b_0, W_1, b_1, ...,
W_{L-1}, b_{L-1}`, where layer `l` has `in_l` inputs (`in_0 = F + C`, then
the previous layer's width) and `out_l` outputs, `W_l` is `in_l * out_l`
values row-major by input (`W_l[i * out_l + o]`) and `b_l` is `out_l`
values. The weights area is everything after the style target weights: its
byte length MUST be a multiple of 4, its value count a multiple of `S`, and
`P` MUST match the layer shapes. Under considerations scoring the layer
bias `b_0` of each style holds the actions' `weight`s.

### 2.2 Squad section (format 16)

The squad lines of brain-v1 section 19. All empty for a brain without them:
`0`, `A` pairs of `NO_ID`, `0`, `0.0`, `0`, `A` zeros, `0.0`, `0.0`, `0`.

| Type | Field |
|---|---|
| u32 | `TK`: token pool count (0..=16) |
| pool[TK] | `name`, `u32 max` (1..=1000000), `u32 per_target` (0 or 1) |
| [A] | per action: `u32 needs_token` (< TK, or `NO_ID`), `u32 token_priority` (a feature < F, or `NO_ID`; not `NO_ID` only when `needs_token` is not) |
| u32 | `RL`: role count (0..=16) |
| role[RL] | `name`, `u32 max` (1..=1000000, or `NO_ID` = no limit), `u32 prefer` (a feature < F, or `NO_ID`) |
| f32 | `role_switch_cost` (0..=1e6) |
| u32 | role bias count (<= `A * 16`) |
| [..] | per `role_bias` line, in file order: `u32 action` (< A), `u32 role` (< RL), `f32 bias` (finite, magnitude <= 1e6) |
| u32[A] | per action: `only_role` mask (bit `r` = role `r` may play it; 0 = every role; no bit at or above `RL`) |
| f32 | `target_switch_cost` (0..=1e6) |
| f32 | `target_keep_bonus` (0..=1e6) |
| u32 | `target_min_commit` (<= 1000000) |

Pool and role names are plain names (letters, digits, `_ - .`), distinct
within their kind.

### 2.3 Routine section (format 17)

Schedule, needs and orders (brain-v1 section 20). Empty for a brain without
them: six zero words.

| Type | Field |
|---|---|
| u32 | `has_schedule` (0 or 1) |
| | if 1: `u32 clock` (a feature < F), `f32 period` (finite, `0 < period <= 1e6`), `u32 offset` (a feature < F, or `NO_ID`), `u32 block_count` (1..=32), then per block: `name`, `f32 lo`, `f32 hi` (each finite in `0..=period`, `lo != hi`), `u32 styles` (mask of the styles the block applies to, no bit at or above `S`; 0 = every style), effect |
| u32 | `NN`: need count (0..=8) |
| need[NN] | `name`, `f32 decay` (0..=1), `u32 satisfied_count` (<= A), then per entry `u32 action` (< A, once per need), `f32 amount` (`0 < amount <= 1`) |
| u32 | need term count (0..=256) |
| [..] | per need term: `u32 action` (< A), `u32 need` (< NN), `f32 weight` (finite, magnitude <= 1e6), `u32 has_curve` (0 or 1), then if 1 a curve |
| u32 | issue count (<= A) |
| [..] | per `issue` line: `u32 action` (< A, at most one per action), `name order`, `u32 priority` (<= 1000000), `u32 expires` (1..=1000000) |
| u32 | order rule count (0..=64) |
| [..] | per `when order` line: `u32 has_name` (0 = `none`, 1 = named), then if 1 `name order` (not `none`), effect (not empty: a legal list or at least one bias); one rule per order |
| u32 | `has_ignore` (0 or 1) |
| | if 1: `f32 cost` (0..=1e6), `u32 condition_count` (1..=8), then per condition a condition |

Block, need and order names are plain names; block names and need names are
distinct. The text loader also refuses a need or an `issue` order called
`none`; the binary reader does not. An order name travels as its
**order code**, FNV-1a 32 of its UTF-8 bytes (start `0x811c9dc5`, per byte
`h = (h ^ b) * 0x01000193` wrapping, a result of 0 becomes 1;
`ekt_order_code`); "no order" is code 0. The binary form stores the names
and a reader computes the codes.

### 2.4 Planner section (format 18)

The planner lines of brain-v1 section 21.

| Type | Field |
|---|---|
| u32 | `NF`: fact count (0..=64) |
| name[NF] | fact names (plain, distinct); fact `k` is bit `k` of a fact word |
| u32 | `plan_nodes` (1..=1024 when `NF > 0`; the reference writer writes 256, the default, when `NF` is 0, and a reader does not check it then) |
| | if `NF > 0`: |
| [A] | per action: `u64 pre_on`, `u64 pre_off`, `u64 eff_on`, `u64 eff_off`, `f32 cost` (finite, 0..=1e6; 1 when not set) |
| u32 | `cost_feature` count (0..=256) |
| [..] | per `cost_feature` line, in file order: `u32 action` (< A), `u32 input` (an input column < `F + C`), `f32 weight` (finite, magnitude <= 1e6) |
| [G] | per goal: `u32 auto` (0 or 1), `u64 want_on`, `u64 want_off` |

Every fact word uses only bits below `NF`; `pre_on & pre_off`,
`eff_on & eff_off` and `want_on & want_off` are 0. An action with a non-zero
`eff_on | eff_off` is a **planner action**; at most 64. A goal's `auto` is 1
exactly when it wants a fact (`want_on | want_off != 0`), and an `auto` goal
needs at least one planner action. When `NF` is 0 the three per-action,
cost and per-goal parts are absent.

### 2.5 Validation

A reader MUST apply the same rules as the text loader where they apply:
every count and id range in the tables; feature and action names non-empty,
at most 256 bytes, no whitespace, none of `, = [ ] #`, no `->`, distinct;
target feature, goal, style, mode, token pool, role, block, need, order and
fact names plain (letters, digits, `_ - .`) and distinct within their kind;
event names distinct; curve parameters valid (finite, magnitude <= 1e6,
`lo < hi`, `k != 0`, points strictly increasing); every weight finite
(layer weights and biases have no magnitude limit: a trained brain may
exceed the text form's 1e6); target weights of every style, goal values,
per-action `switch_cost` and `keep_bonus`, and `remember` weights finite
with magnitude <= 1e6 (per-action `switch_cost` and `keep_bonus` >= 0); the
global `switch_cost` finite and >= 0; `complete_at` in `(0, 1e6]`; plan
steps `< A` followed only by `NO_ID`; a derived column names features `< F`,
has a curve or a `times`, and is not repeated; considers name an action and
a feature `< F`; at most one target curve per (action, target feature);
remember lines name an action and an event and are not repeated per
(action, event).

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

Squad, routine and planner (formats 16 to 18): the ranges of sections 2.2
to 2.4. Rules the text loader adds and the binary reader does not check: a
`role_bias` line repeated for one (action, role), a need term repeated for
one (action, need), a need or an `issue` order called `none`, and a schedule
whose `offset` is its `clock`.

### 2.6 Text and binary are the same brain

`from_bytes(to_bytes(b)) == b` for every brain (brain equality ignores the
declared ranges and the source line numbers), and a text brain's decisions
do not depend on which form it was loaded from (`think/binary-twin-*`). The
text form of a binary brain exists only for a single layer (section 17 of
[brain-v1](brain-v1.md)).

### 2.7 Older binary formats

Readers MUST read formats 9 to 18 (`Brain::from_bytes`); each lacks the
fields added after it, which read as their defaults:

| Format | Lacks |
|---|---|
| 17 | the planner section (no facts, `plan_nodes` 256) |
| 16 | the above, and the routine section (no schedule, needs or orders) |
| 15 | the above, and the squad section (no pools or roles, every `needs_token` and `token_priority` `NO_ID`, every `only_role` mask 0, every squad setting 0) |
| 14 | the above, and the modes (`MD` and `TR` are absent: no modes) |
| 13 | the above, and `scoring` and `temperature` (utility, 0) |
| 12 | the above, and `times` in derived columns (the `u32 times` word is absent; tag `0xFFFFFFFF` is invalid) |
| 11 | the above, and `variety` (1) |
| 10 | the above, and events and `remember` lines (the two counts are absent) |
| 9 | the above, and `min_commit` / `cooldown` and target curves (the per-action pair and the target curve count are absent) |

Each section, when present, sits between the transitions and the style
names in the order of the format that added it. Formats below 9 are not
read. A format above 18 is refused.

## Revision history

| Revision | Suite | Changes |
|---|---|---|
| 1 | 1.0.0 | `replay-v5.md`: replay formats 1 to 5, binary brain formats 9 to 13. |
| 2 | 2.0.0 | `replay-v7.md`: replay formats 6 (`RECM` mode records; the candidate row's reserved words become `mode_id`, `mode_age_pulses`) and 7 (`RECP` perception records and their re-run); which version a writer writes; the digest of `ekt_replay_digest_file`. Binary brain formats 14 (scoring, temperature) and 15 (modes, transitions). |
| 3 | 2.2.0 | `replay-v11.md`: replay formats 8 (`RECL` life records, `RECO` life events, the resident state words), 9 (`RECS` squad records), 10 (`RECR` routine records) and 11 (the planner words of a resident, the life record's `plan_budget`, the set-facts event); the writer's choice of version; the re-decision of the new records, the report's new fields and the digest's life hash; trimming. Binary brain formats 16 (squad section), 17 (routine section) and 18 (planner section); the shared condition and effect encodings. Section numbers changed (1.4 resident state words, 2.2 to 2.4 the new sections). |
