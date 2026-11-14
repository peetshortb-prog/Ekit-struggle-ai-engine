# Fatelock replay file, format 12: think records

Status: normative. Document revision 1 of this addendum. It extends the
replay file of `replay-v11.md` (formats 1 to 11; on this branch's base the
format-7 document is `replay-v7.md`, and `replay-v11.md` arrives with the
spec PR for formats 8 to 11) by one record kind; every other part of the
file is unchanged. Reference: `ekit-core` `replay.rs`
(`ReplayLog::record_think`, `ThinkCall`, `ReplayFile`, `ThinkRecord`),
`thinker/args.rs` (`CpuThinker::think`), `ekit-ffi`
`ekt_replay_record_think`. Conformance vectors: `replay/format12-*`
(suite 2.5.0). The vector generator writes format 12 with its own encoder,
which is checked against the engine's writer byte for byte.

As in replay-v11, everything is **little-endian**, `f32` is stored as its
bits in a `u32`, there is no padding, and a reader MUST refuse (an error,
never a crash) a file that is truncated, has bytes after its end or breaks
a rule below. Through the C ABI a refused file returns
`EKT_STATUS_INVALID_ARGUMENT` (2).

## 1. What format 12 adds

A **think record** holds one `ekt_think` call (`CpuThinker::think`) with
the options of the 1.0 args call that change decisions: candidate scoring
(`candidate_runs`, `candidate_list`), action outcomes (`outcomes`) and
fixed-point rows (`input_format`, `fixed_inputs`), plus the chosen
candidate of each row (`out_candidate`), the determinism-checks flag, and,
when the call had them, each row's mode after the call and the life call.
The why snapshot and traces change no decision and are not stored. The
determinism-checks flag is stored only in think records, that is only for
calls with one of the options above; a call without them is written as an
older record (below), which has no place for it.

Writers write a think record only for a call that used candidates,
outcomes, chosen candidates or fixed-point rows; any other `ekt_think` call
is written as the `RECD`, `RECM` or `RECL` record that holds it (section
1.2 of replay-v11), so a log without such a call keeps its older format.
A log with at least one think record is written as **format 12**;
otherwise the writer picks the format as replay-v11 section 1.1 says.

## 2. Header

The header is the format-11 header with `format_version` = 12.

## 3. The think record

| Marker | Bytes | Record | Formats |
|---|---|---|---|
| `0x52454354` | `RECT` | an `ekt_think` call with its options | 12 and later |

A `RECT` marker in a file of format 11 or lower MUST be refused ("record
marker missing").

| Words | Field |
|---|---|
| 1 | marker `0x52454354` |
| 1 | `rows` (>= 1) |
| 1 | `row_stride`: raw fields per row as given to the call |
| 1 | `in_len`: input values (floats or integers); MUST equal `rows * row_stride` ("think record in_len is not rows * row_stride") |
| 2 | `state_version`, low word then high word |
| 1 | `flags` (below); every other bit MUST be 0 ("unknown think record flags") |
| 1 | `input_format`: 0 `f32`, 1 Q16.16 `int32`, 2 raw Q48.16 `int64` (`EKT_INPUT_*`); anything else MUST be refused |
| 1 | `list_len`: candidates in the list; MUST be 0 without flag bit 2 |
| 2 | `pulse`, low word then high word (0 without flag bit 1) |
| 1 | `plan_budget`: the planner node budget the call ran with (`ekt_replay_set_planner_budget`; 0 without flag bit 1) |
| `in_len * IW` | the inputs as given: `f32` bits (`IW` = 1), the `int32` as its two's-complement word (`IW` = 1), or the `int64` as its low then high word (`IW` = 2) |
| `rows * CW` | candidate rows (`EktNpcCandidates`, `CW` = 289, replay-v11 section 1.3) |
| `rows * 5` | `before`: the decisions the call started from |
| `rows * 5` | `after`: the decisions the call produced |
| `rows * 4` | flag bit 0: each row's mode state after the call |
| `rows * 2` | flag bit 2: each row's candidate run (`first`, `count`) |
| `list_len * 8` | flag bit 2: the candidate list, each `EktCandidate`: `id`, `action_id`, `score` (f32), `features[4]` (f32), `reserved` |
| `rows` | flag bit 4: each row's chosen candidate index in its run (`NO_ID` for none) |
| `rows` | flag bit 3: each row's action outcome (`EKT_OUTCOME_*`) |
| `rows` | flag bit 1: `residents`, each row's resident index |
| `rows * 45` | flag bit 1: each row's resident state **before** the call (replay-v11 section 1.4) |
| `rows * 45` | flag bit 1: each row's resident state **after** the call |
| 10 | the call's report (replay-v11 section 1.2) |

`flags`:

| Bit | Value | Meaning |
|---|---|---|
| 0 | 1 | mode states follow the decisions |
| 1 | 2 | a life call: pulse, budget, residents and their states |
| 2 | 4 | candidate scoring: runs and list |
| 3 | 8 | action outcomes |
| 4 | 16 | the chosen candidates |
| 5 | 32 | the call ran with the determinism checks (informative) |

A think record is `12 + in_len * IW + rows * (CW + 10 + M + R + C + O + L)
+ list_len * 8 + 10` words, where `M` = 4 with bit 0, `R` = 2 with bit 2,
`C` = 1 with bit 4, `O` = 1 with bit 3, `L` = 91 with bit 1, each else 0.
The values stored are those the call was given; a reader does not check
them (a value the call would refuse, such as a run past the list or a
candidate with its reserved word set, makes the re-decided call fail, and
the record does not match).

A think record is a decision record for grouping (replay-v11 section 1.2),
for `record_count`, `dropped_before` and trimming. A reader MAY expose the
fixed-point rows converted to `f32` the way decision-math-v3 converts them;
the re-decision uses the integers.

## 4. Re-deciding a think record

Step 3 of the check (replay-v11 section 1.5) for a `RECT` record:
`ekt_think` with the record's `state_version`, the embedded adapter and
`row_stride`, the stored inputs in their `input_format`, the candidate
rows, `before` as the starting decisions, and each stored option: the
candidate runs and list (and, with them, an `out_candidate` output),
the outcomes, and with bit 1 a life table built as for a `RECL` record
(one resident per distinct resident index, in order of first appearance,
set from the first row's stored state before), the planner node budget
`plan_budget` and `pulse`. The determinism checks are off: each record
re-decides on its own, whatever ran before it.

Step 4 compares as for the other records (decisions, the report's counts
and `state_version`, the mode states with bit 0, the resident states after
with bit 1) and, with bits 2 and 4, each row's chosen candidate index. A
difference there is a mismatch of kind **8, candidate**
(`EKT_REPLAY_MISMATCH_CANDIDATE`). Step 5 (life forward) and the digest
treat a think record with bit 1 as a life record: it counts in
`life_records`, and its residents after the call feed the life hash.

## 5. Compatibility

* Readers MUST read formats 1 to 12. Writers MUST write format 12 only for
  a log that holds a think record.
* Every format-11 file is read exactly as before; format 12 changes no
  existing record.
* `EktThinkArgs` fields that do not change a decision (`out_why`,
  `why_size`, the traces) are not stored; a later field that does change
  one takes a new `flags` bit (refused by this revision's readers) or a new
  format.

## Revision history

| Revision | Suite | Changes |
|---|---|---|
| 1 | 2.5.0 | Replay format 12: the `RECT` think record and its re-decision; mismatch kind 8. `in_len` is `rows * row_stride`. |
