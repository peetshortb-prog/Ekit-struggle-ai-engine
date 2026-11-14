# Fatelock conformance suite

Language-neutral test vectors for the [Fatelock specifications](../spec/README.md):
inputs (a brain, an adapter, rows, candidates, the decisions a call starts
from) and the exact outputs the reference engine produced (decision bits,
report counts, traces, statuses). An implementation of Fatelock, in any
language, conforms to a suite version when it passes every vector of it.

Suite 2.6.0: **236 vectors**, for brain feature level 18 (binary brain
format 19), decision math 3, replay formats 1 to 7, 12 and 13, perception 1
and AIHASH 1, as the reference engine writes them at brain format 19 / replay
format 13. The [specifications](../spec/README.md) describe every one of
these formats; brain formats 16 to 18 and replay formats 8 to 11 (squad,
routine and planner lines, life records) are in
[brain-v1](../spec/brain-v1.md) revision 6 and
[replay-v11](../spec/replay-v11.md). No vector yet covers the squad,
routine or planner lines or replay formats 8 to 11.

| Kind | Vectors | Checks | Reachable through the C ABI |
|---|---|---|---|
| `think` | 56 (118 calls, 1,657 rows) | Decisions, reports, traces and (brains with modes) each row's mode of `ekt_thinker_think_cpu`; with the 1.0 options (candidates, outcomes, fixed-point rows), of `ekt_think` and its candidate indices | yes |
| `life` | 4 (25 life calls) | `ekt_thinker_think_life` sequences, events, the resident table after each call (`ekt_life_info`) and its EKIT-AIHASH (`ekt_life_hash`) | yes |
| `brain_reject` | 108 | Text, composed and binary brains that MUST be refused | yes |
| `adapter_reject` | 11 | Adapters that MUST be refused | yes |
| `replay` | 38 | Replay files of formats 1 to 7 (plain, mode and perception records, mismatches), format 12 (`ekt_think` records with candidates, outcomes, fixed-point rows and chosen candidates; a tampered candidate and a wrong chosen index), format 13 (compact frames: plain, modes, perception, think, key frames, a wrapped ring) and malformed files, through `ekt_replay_check_file` | yes |
| `hash` | 1 (38 cases) | `ekt_decisions_hash` (EKIT-AIHASH v1) | yes |
| `perception` | 9 (249 steps) | The memory helpers: `ekt_memory_create`, `_perceive`, `_view`, `_known_target`, `_stimulus`, `_write_features`, `_write_target_features`, `_mark_searched`, `_reset_row`, `_propose_search` | yes |
| `exp` | 1 (2,306 cases) | The engine's `exp`, bit for bit | no (reference-only) |
| `curve` | 1 (12 curves x 24 inputs) | Every curve kind on edge inputs | no (reference-only) |
| `brain_binary` | 5 | A text brain's binary form (format 19, with its source map), byte for byte, and its brain hash (EKIT-BRAINHASH v1, `ekt_brain_hash`) | no (reference-only) |

Through the C ABI, `ekt_think` takes exactly `batch_rows` rows of input
(`EKT_STATUS_SHAPE_MISMATCH`, status 3, otherwise). The second call of
`think/args-fixed-q16` and `think/args-fixed-q48` gives a short buffer, to
pin what the decision math does with one (the rows it misses fail). A
runner that calls `ekt_think` checks that this call is refused with status
3 and skips its expected outputs (the reference runner does); a runner on
the Rust API, or on another implementation, checks the outputs.

2.6.0 added 14 `replay` vectors of replay format 13
([replay-v13](../spec/replay-v13.md), compact recordings):
`format13-battle`, `-key-frames`, `-modes`, `-perception`, `-think`
(the format-12 think file upgraded) and `-dropped` (a ring that dropped
whole key groups), and six malformed format-13 files (a frame without
`RECZ`, an unknown frame flag, an unknown record marker in a frame, a
frame cut short, a first frame that is not a key frame, an unknown
section mode, a checksum frame that does not match, a section claiming
more words than its bytes can hold); every written format-13 file ends
with its `RECK` checksum frame. The engine now writes format 13; the older vectors are
still exactly what it writes, expanded (`expand_replay`), and the
generator checks the frames with its own decoder of the spec. No other
expected value changed apart from `suite_version` and the manifest's
`replay_format_version`.

2.5.0 added 5 `replay` vectors of replay format 12
([replay-v12](../spec/replay-v12.md)): `format12-think` (four `ekt_think`
calls with float, Q16.16 and Q48.16 rows, candidate runs, outcomes and
chosen candidates), `format12-think-tampered-candidate`,
`format12-think-candidate-mismatch` (mismatch kind 8),
`malformed-think-record-in-format-11` and
`malformed-think-record-unknown-flag`. Every replay vector's expected
report now includes `first_mismatch_kind`; no other expected value
changed apart from `suite_version`.

2.4.0 re-recorded every vector at brain format 19 (the source map,
style-block lines included as `EKT_RULE_STYLE` rules;
`brain_reject/binary-format-20` is now the too-new format) and added
`brain_hash` to each `brain_binary` vector; no expected decision changed.

2.3.0 added 6 `think` vectors for the options of the 1.0 args call
`ekt_think` (`think/args-*`): candidate scoring (`candidate_runs`,
`candidate_list`, expected `candidate_index`) under utility and
considerations scoring, action outcomes (`outcomes`), Q16.16 and Q48.16
rows (`input_format`, `fixed_rows`), and all of them at once. No brain
format change: candidates are scored by the existing `target` lines. Every
2.2.0 vector is unchanged apart from its `suite_version`; the runner needs
one more symbol, `ekt_think`.

2.2.0 re-recorded the vectors for brain format 18 / replay format 11 (the
engine's formats after the squad, schedules and planner changes); no
expected decision, report, trace, hash or status changed. The binary
brains (`brain_binary/*`, the binary twins of `think/*`, the binary
refusals) and the brain embedded in every replay file are now format 18
bytes; `brain_reject/min-format-too-new` declares `min_format = 19` and
`brain_reject/binary-format-16` became `binary-format-19` (16 to 18 are
valid formats now), and the `min_format` refusal messages name 18 as the
highest level.

2.1.0 removed the `checks` kind (22 vectors of the Workbench's `.checks`
language): the checks vectors moved to the Workbench, which is a separate
product. Every other vector is unchanged apart from its `suite_version`.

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

The reference-only kinds have no C entry point: an implementation checks
them with its own unit tests (they pin the pieces the decision vectors
depend on, so a failure there points at the cause).

## Layout

```text
conformance/
  manifest.json            suite name and version, spec versions, every vector
  vectors/<kind>/<id>.json one vector per file
  vectors/replay/*.uaereplay
```

`manifest.json` lists the vectors in order with their `kind`, `file` and
`covers` (the brain keywords and behaviours each one exercises), and the
versions the suite was generated for: `decision_math_version` (3),
`brain_format_version` (15), `brain_max_min_format` (15),
`replay_format_version` (7), `aihash_version` (1), `c_abi_version` (1).

## Vector format

Every vector is a JSON object with `suite`, `suite_version`, `id`, `kind`,
`description` and `covers`. Conventions:

* **Every `f32` is a string of its bits**: `"0x3f800000"` is 1.0. NaN
  payloads, infinities and the sign of zero are exact. Compare outputs by
  bits, never by value.
* **Every `u64` hash and seed is a string** `"0x0123456789abcdef"` (exact in
  every JSON reader).
* `NO_ID` is the number `4294967295`.
* `brain` is `{"text": "..."}`, `{"binary_hex": "..."}` (a binary brain,
  load it from memory), or `{"files": {"name": "text", ...}, "main": "name"}`
  (write the files into a fresh folder, keeping the relative paths, and load
  `main` from disk: these vectors use `include`).
* `adapter`, when present, is the adapter's text.

### `think`

```json
{
  "kind": "think",
  "brain": {"text": "..."},
  "adapter": "...",            // absent: rows are direct features
  "max_batch": 8,              // the thinker's max_batch and max_trace
  "calls": [{
    "state_version": 3,
    "row_stride": 2,
    "rows": ["0x3e800000", ...],          // the flat raw buffer, exactly this long
    "candidates": [{"npc_id": 0, "trace_sample": 1, "legal_count": 3,
                    "legal_verbs": [0, 1, 2]}, ...],
    "before": [{"verb_id": ..., "action_id": ..., "target_id": ...,
                "waypoint_id": ..., "score": "0x..."}, ...],
    "expect": {
      "status": 0,
      "decisions": [...],                 // all B rows, bit for bit
      "modes": [{"mode_id": ..., "mode_age_pulses": ..., "from_mode_id": ...,
                 "transition": ...}, ...], // brains with modes only
      "report": {"rows_processed": ..., "rows_failed": ..., "rows_no_legal": ...,
                 "trace_count": ..., "used_gpu": 0, "state_version": 3},
      "traces": [{"npc_id": ..., "goal_id": ..., "plan_step": ..., "action_id": ...,
                  "target_id": ..., "waypoint_id": ..., "score": "0x...",
                  "top_feature_id": ..., "reason": ..., "goal_age_pulses": ...,
                  "style_id": ..., "mode_id": ..., "mode_from_id": ...,
                  "mode_transition": ...}, ...]
    }
  }]
}
```

Create one thinker per vector (`max_batch` rows, `max_batch` traces, one
thread) and make the calls in order, each starting from its own `before`.
A candidate lists only the fields that differ from the defaults; arrays are
prefixes (the rest keep their defaults). The defaults are those of
`EktNpcCandidates` with every field 0 except `last_verb_id = NO_ID`,
`prev_verb_id = NO_ID` and `legal_verbs[*] = NO_ID` (`mode_id` and
`mode_age_pulses` are fields like the others; `reserved` is an array of one
word). When `expect.status` is not 0 the call MUST return that status (`3`
shape mismatch, `4` capacity exceeded, `2` invalid argument);
`reference_error` is the reference engine's message. When `expect.modes` is
present, `ekt_thinker_modes` after the call MUST return exactly those rows
(the reserved tail is not listed). The vectors of a brain with modes already
carry each row's mode from the previous call in its candidates, as a game
would send it back.

A call with any of these fields goes through `ekt_think` (an
`EktThinkArgs` with the call's rows, candidates, decisions, traces and
report, and these options), not `ekt_thinker_think_cpu`:

* `input_format` (`1` Q16.16, `2` Q48.16) with `fixed_rows`, the raw
  integers (signed JSON numbers) in place of `rows` (`fixed_inputs`,
  `fixed_input_len`);
* `candidate_runs` (`[{"first", "count"}]`, one per row) and
  `candidate_list` (`[{"id", "action_id", "score", "features"}]`, floats
  as bits, `reserved` 0): candidate scoring;
* `outcomes`: one `EKT_OUTCOME_*` per row.

`expect.candidate_index` (successful calls) is what `out_candidate` MUST
hold afterwards.

### `life`

As `think`, plus `max_residents` and a list of `steps` run against one
resident table (`ekt_life_create(max_residents)`), in order:

* `{"op": "event", "resident": r, "event": e}`: `ekt_life_push_event`; a
  `status` is given when it MUST be refused.
* `{"op": "think", ...call fields..., "residents": [...], "pulse": p}`:
  `ekt_thinker_think_life`, checked like a `think` call.
* `{"op": "info", "resident": r, "expect": {...}}`: `ekt_life_info`; every
  field of `EktResidentInfo` but `reserved` (`progress` as bits; `memory`
  oldest first).
* `{"op": "hash", "seed": "0x...", "expect": "0x..."}`:
  `ekt_life_hash(life, seed)` MUST give `expect` ([aihash-v1](../spec/aihash-v1.md));
  the seed is the `ekt_decisions_hash` of the call's decisions keyed by its
  pulse.

### `brain_reject`, `adapter_reject`

Loading the brain (or, for `adapter_reject`, the adapter against the brain,
which loads) MUST fail with `expect.status` (2). `reference.line` and
`reference.message` are the reference engine's error; an implementation
SHOULD report the same line.

### `replay`

`file` is a replay file beside the vector. `ekt_replay_check_file` MUST
return `expect.status`, and for 0 the report `expect.report` (`records`,
`rows`, `mismatched_records`, `first_mismatch_record`,
`first_mismatch_row`, `first_mismatch_kind` (since 2.5.0),
`dropped_before`). `reference` adds the file's `format_version`,
`math_version`, record count, how many records carry modes, perception
and think options (`think_records`), and an FNV-1a 64 digest of every stored `after`
decision (each of the 5 words as 4 little-endian bytes) for implementations
that decode replays themselves.

### `hash`

`cases` is a list of `{"decisions": [...], "seed": "0x...", "expect":
"0x..."}`: `ekt_decisions_hash(decisions, rows, seed)` MUST give `expect`.

### `perception`

`config` is an `EktMemoryConfig` (every field: floats as bits, `max_age`),
`rows` the table's rows. `ekt_memory_create(config, rows)` MUST return
`expect.status` when the vector has an `expect` (a refused tuning; then
there are no steps), else 0. Then `steps` run in order against that one
table; each has an `expect` with a `status` the call MUST return, and for
status 0 the values it MUST produce:

* `perceive`: `inputs` (each `EktPerceiveInput` field; `targets` lists the
  first `target_count` slots in full, the others keep their defaults:
  `target_id = NO_ID`, `light` 1.0, the rest 0) and `noises`.
* `view` (`row`): `expect.view` is every `EktMemoryView` field but
  `reserved`.
* `known` (`row`, `target_id`): `expect.known` is `{known, familiarity,
  threat}`.
* `stimulus` (`row`, `index`): `expect.stimulus` is the stimulus (without
  `reserved`), or `null` when the row holds fewer.
* `write_features` (`binding`, `memory_rows`, `row_stride`, `raw`): the raw
  buffer after the call is `expect.raw`.
* `write_target_features` (`binding`, `memory_rows`, `candidates`): the
  candidate rows after the call are `expect.candidates`.
* `mark_searched` (`row`, `pos`), `reset_row` (`row`): status only.
* `propose_search` (`row`, `waypoints` as `{id, pos}`, `max_ids`):
  `expect.ids` are the ids written.

A binding is `{"columns": [10 ids], "familiarity_slot": ...,
"threat_slot": ...}`.

### `exp`, `curve`, `brain_binary`

* `exp`: `cases` is a list of `[x, exp(x)]` bit pairs.
* `curve`: `cases` is a list of `{"curve": "<text after 'curve'>",
  "points": [[x, y], ...]}`.
* `brain_binary`: `binary_hex` is `brain.text`'s binary form (format 19);
  loading it gives the same brain; `brain_hash` is the hex EKIT-BRAINHASH v1
  of either (spec/brain-v1.md section 18).

## Running the suite against your library: `certify`

If your implementation is a C library exporting the Fatelock C ABI 1 entry
points below, `certify` runs everything for you:

```sh
cargo run --release -p ekit-ffi --example certify -- \
    --lib /path/to/libyourekt.so \
    --implementation "Your Engine 2.2.0" \
    --compiler "clang 18.1.8 -O2 -ffp-contract=off" \
    --out report.json
```

Without `--lib` it certifies this engine. It needs these symbols, with the
signatures of [`crates/ekit-ffi/include/ekt.h`](../crates/ekit-ffi/include/ekt.h):
`ekt_abi_version`, `ekt_brain_load`, `ekt_brain_load_file`,
`ekt_brain_destroy`, `ekt_adapter_load_text`, `ekt_adapter_destroy`,
`ekt_thinker_create`, `ekt_thinker_destroy`, `ekt_thinker_think_cpu`,
`ekt_thinker_think_life`, `ekt_life_create`, `ekt_life_destroy`,
`ekt_life_push_event`, `ekt_life_info`, `ekt_replay_create`,
`ekt_replay_destroy`, `ekt_replay_record`, `ekt_replay_write`,
`ekt_replay_check_file` (suite 1), and since suite 2.0.0
`ekt_thinker_modes`, `ekt_replay_record_modes`, `ekt_decisions_hash`,
`ekt_life_hash`, `ekt_memory_create`, `ekt_memory_destroy`,
`ekt_memory_perceive`, `ekt_memory_view`, `ekt_memory_write_features`,
`ekt_memory_write_target_features`, `ekt_memory_known_target`,
`ekt_memory_stimulus`, `ekt_memory_mark_searched`,
`ekt_memory_propose_search`, `ekt_memory_reset_row`, and since suite 2.3.0
`ekt_think` (35 in all).

It runs every vector once, then the **desync checks**:

| Check | What it proves |
|---|---|
| `threads` | The decision vectors on a thinker with 4 threads (a 520-row call is split across them) decide the same bits and the same modes. |
| `row-by-row` | Every think call decided one row per call gives the same bits as the batch (rows are independent). |
| `host-float-modes` | With flush-to-zero and denormals-are-zero set on the calling thread (x86_64 MXCSR, AArch64 FPCR), the bits do not change: the library must restore IEEE defaults itself. |
| `repeat` | The whole suite run again in the same process gives the same outcomes (no state leaks). |
| `replay-round-trip` | Each `think` vector with an adapter is recorded with the library's own replay log (`ekt_replay_record_modes` for a brain with modes), written, and re-decided by its own `ekt_replay_check_file` with no mismatch. |

Run it on every platform you claim (each OS, CPU and compiler
configuration); each run is one report. The exit status is 0 only when
every vector and every check passed.

### Running the vectors yourself

An implementation in another language, or one without the C ABI, runs the
vectors with its own harness: read `manifest.json`, open each vector, and
apply the rules of the section above. The reference harness is
[`crates/ekit-ffi/tests/conformance/suite.rs`](../crates/ekit-ffi/tests/conformance/suite.rs)
(about 1,900 lines of Rust; the JSON reader it uses is
[`json.rs`](../crates/ekit-ffi/tests/conformance/json.rs)).

## The report

```json
{
  "report_format": "ekit-certify-report/1",
  "implementation": {"name": "...", "library": "...", "abi_version": 1},
  "platform": {"os": "linux", "arch": "x86_64", "family": "unix", "endian": "little"},
  "compiler": "...",
  "suite": "ekit-conformance",
  "suite_version": "2.2.0",
  "suite_manifest_sha256": "...",
  "generated_unix": 1793000000,
  "summary": {"vectors": 211, "passed": 204, "failed": 0, "skipped": 7,
              "desync_checks": 5, "desync_failed": 0},
  "verdict": "pass",
  "results": [{"id": "think/targets", "kind": "think", "status": "pass"}, ...],
  "desync": [{"check": "threads", "what": "...", "status": "pass",
              "vectors": 54, "failures": []}, ...],
  "sha256": "..."
}
```

`sha256` is the SHA-256 of the report's **canonical form**: the report
object without `sha256` (and without `signature`), serialised as compact
JSON (no whitespace, keys in the order written, strings escaped only for `"`,
`\`, and control characters). Anyone can recompute it:

```python
import json, hashlib
r = json.load(open("report.json")); want = r.pop("sha256"); r.pop("signature", None)
assert hashlib.sha256(json.dumps(r, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest() == want
```

`suite_manifest_sha256` pins the exact suite that was run (LF line ends).

### Signing (the vendor's step)

`certify` does not sign. Fatelock holds an **Ed25519** signing key and signs
reports it has verified; the public key is published with the
specifications. The signature covers the same canonical bytes as `sha256`:

1. Recompute `sha256` as above and reject the report if it differs.
2. Re-run `certify` (or review the submitter's run) for the platform.
3. Sign: `sig = Ed25519.sign(vendor_key, canonical_bytes)`.
4. Add `"signature": {"alg": "ed25519", "key_id": "<published key id>",
   "value": "<base64 of sig>"}` after `sha256`.

Verifying a signed report: drop `signature` and `sha256`, serialise
canonically, check `sha256`, then check the Ed25519 signature against the
published key. Keys are rotated by publishing a new `key_id`; reports signed
with a retired key stay valid for the suite version they name.

## The Verified mark

"**Fatelock Verified**" may be used for an
implementation, on a named platform, for a named suite version, when Fatelock
has signed a report for it whose `verdict` is `pass`. The mark names what was
verified: "Fatelock Verified: suite 2.2.0, linux/x86_64, clang 18". It is not
transferable to other platforms, compilers or suite versions; a new suite
version requires a new report. Fatelock maintains the specifications and the
suite, and decides what the mark means; implementing the specifications needs
no permission.

## Regenerating (maintainers)

The vectors are generated by the reference engine
([`tests/conformance/gen.rs`](../crates/ekit-ffi/tests/conformance/gen.rs));
CI checks the committed files are exactly what it generates and that the
engine passes them through its own C ABI, on Linux, macOS and Windows.
After a deliberate change (a decision-math bump, a new vector):

```sh
EKT_WRITE_CONFORMANCE=1 cargo test -p ekit-ffi --test conformance
```

Bump `SUITE_VERSION` (in `suite.rs`) whenever the vector
set changes. The `the_spec_replay_encoder_writes_what_the_engine_writes`
test checks the generator's own encoder of the format-7 layouts
(`spec/replay-v7.md`, repeated in `spec/replay-v11.md`) against the
engine's `ReplayLog::to_bytes` for plain, mode and perception records.
