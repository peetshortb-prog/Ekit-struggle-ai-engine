# Conformance suite changelog

What each suite version changed. The current suite is described in
[README.md](README.md).

## 2.8.0

2.8.0 adds 7 vectors and updates 1 binary-reject id for Brain format 20 (`4..16` target features via side arrays) and Replay format 15 ([replay-v15](../spec/replay-v15.md)):
- `think/args-target-side-slots` and `think/args-target-side-candidates` exercising `EktTargetFeaturesExtra` (`row_features` and `cand_features`) across `16` target features and style overrides (`STYLE_SLOT_TARGET_EXT`);
- `brain_binary/format-20-side-targets` pinning Format 20 binary layout and brain hash (`brain_binary/*` with `<= 4` target features stay Format 19);
- `brain_reject/more-than-16-target-features`, `brain_reject/binary-format-19-over-4-targets`, and `brain_reject/binary-format-21` (replacing `binary-format-20`);
- `replay/format15-think-target-side` and `replay/malformed-format14-think-target-side-flag` (`THINK_TARGET_SIDE` flag `256` rejected in format 14).
Manifest `brain_format_version` is now `20`, `brain_max_min_format` `20`, and `replay_format_version` `15` (`specs` includes `spec/replay-v15.md`). Older vector expected values are unchanged.

## 2.7.0

2.7.0 added 2 `replay` vectors for replay format 14
([replay-v14](../spec/replay-v14.md), `THINK_SQUAD` / `THINK_ROUTINE` on
`RECT`): `format14-think-squad-routine` (a format-14 `RECT` recording
with `SharedTokenBoard` claims, `OrderBoard` slots, and
`Candidate::token_slot_id`) and `malformed-format13-think-squad-flag`
(confirming format 13 continues to refuse `THINK_SQUAD` flag `64`). The
manifest `replay_format_version` is now `14` (`specs` includes
`spec/replay-v14.md`). No decision or older vector expected value changed.

## 2.6.0

2.6.0 added 14 `replay` vectors of replay format 13
([replay-v13](../spec/replay-v13.md), compact recordings):
`format13-battle`, `-key-frames`, `-modes`, `-perception`, `-think`
(the format-12 think file upgraded) and `-dropped` (a ring that dropped
whole key groups), and eight malformed format-13 files (a frame without
`RECZ`, an unknown frame flag, an unknown record marker in a frame, a
frame cut short, a first frame that is not a key frame, an unknown
section mode, a checksum frame that does not match, a section claiming
more words than its bytes can hold); every written format-13 file ends
with its `RECK` checksum frame. The engine now writes format 13; the older vectors are
still exactly what it writes, expanded (`expand_replay`), and the
generator checks the frames with its own decoder of the spec. No other
expected value changed apart from `suite_version` and the manifest's
`replay_format_version`.

## 2.5.0

2.5.0 added 5 `replay` vectors of replay format 12
([replay-v12](../spec/replay-v12.md)): `format12-think` (four `ekt_think`
calls with float, Q16.16 and Q48.16 rows, candidate runs, outcomes and
chosen candidates), `format12-think-tampered-candidate`,
`format12-think-candidate-mismatch` (mismatch kind 8),
`malformed-think-record-in-format-11` and
`malformed-think-record-unknown-flag`. Every replay vector's expected
report now includes `first_mismatch_kind`; no other expected value
changed apart from `suite_version`.

## 2.4.0

2.4.0 re-recorded every vector at brain format 19 (the source map,
style-block lines included as `EKT_RULE_STYLE` rules;
`brain_reject/binary-format-20` is now the too-new format) and added
`brain_hash` to each `brain_binary` vector; no expected decision changed.

## 2.3.0

2.3.0 added 6 `think` vectors for the options of the 1.0 args call
`ekt_think` (`think/args-*`): candidate scoring (`candidate_runs`,
`candidate_list`, expected `candidate_index`) under utility and
considerations scoring, action outcomes (`outcomes`), Q16.16 and Q48.16
rows (`input_format`, `fixed_rows`), and all of them at once. No brain
format change: candidates are scored by the existing `target` lines. Every
2.2.0 vector is unchanged apart from its `suite_version`; the runner needs
one more symbol, `ekt_think`.

## 2.2.0

2.2.0 re-recorded the vectors for brain format 18 / replay format 11 (the
engine's formats after the squad, schedules and planner changes); no
expected decision, report, trace, hash or status changed. The binary
brains (`brain_binary/*`, the binary twins of `think/*`, the binary
refusals) and the brain embedded in every replay file are now format 18
bytes; `brain_reject/min-format-too-new` declares `min_format = 19` and
`brain_reject/binary-format-16` became `binary-format-19` (16 to 18 are
valid formats now), and the `min_format` refusal messages name 18 as the
highest level.

## 2.1.0

2.1.0 removed the `checks` kind (22 vectors of the Workbench's `.checks`
language): the checks vectors moved to the Workbench, which is a separate
product. Every other vector is unchanged apart from its `suite_version`.

## 2.0.0

What 2.0.0 added to 1.0.0: candidate rows carry `mode_id` and
`mode_age_pulses`, traces carry `mode_id`, `mode_from_id` and
`mode_transition`, think calls of a brain with modes expect each row's mode,
life vectors check the life hash after every call, the kinds `hash` and
`perception` are new; vectors for modes (`think/modes-*`), considerations
scoring (`think/considerations-*`), declared ranges, perception adapter
fields, overflowing rows (`think/overflow-canonical`), 38 new refusals of the
level 14 and 15 grammar, binary brains of formats 14 and 15, and replay
formats 6 and 7. Every 1.0.0 vector that still applies is kept with the same
expected decisions; `brain_reject/min-format-too-new` and
`binary-format-14` moved to level and format 16, the format-5 log vectors
became format 6 (what the engine writes now), and `replay/malformed-format-6`
(format 6 is valid now) became `malformed-unknown-format`.
