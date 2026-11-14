# Fatelock specifications

Fatelock decides what game characters do: one text
**brain** per role, the same decision bits on every machine, behind a C ABI.
These documents specify everything another implementation needs to make the
same decisions as this engine, bit for bit:

| Document | What it fixes | Version of the thing | Revision |
|---|---|---|---|
| [brain-v1.md](brain-v1.md) | The text brain language: lexical rules, grammar (EBNF), every keyword, considerations scoring, modes and transitions, squad lines, routines (schedules, needs, orders), the planner lines, declared ranges, limits, errors, `min_format`, composition (`include`, `const`, `override action`), the observation adapter (with its `perceive.` fields) | Brain language 1, feature level (`min_format`) 18 | 6 |
| [decision-math-v3.md](decision-math-v3.md) | How a decision is computed: the mode step, scores (utility logits and considerations), curves, the engine's `exp` (bit-exact), softmax, targets, waypoints, the supervisor, variety, ties, NaN (the canonical NaN) and infinity, the life path (goals, plans, memory), traces, float-mode requirements, the `ekt_think` options (fixed-point rows, candidates, outcomes) | Decision math 3 (`DECISION_MATH_VERSION`) | 3 |
| [replay-v7.md](replay-v7.md) | Byte layouts: the replay file (`UAEREPL1`, formats 1 to 7: decision, mode and perception records) and its re-check, the binary brain (`UAEBRN01`, formats 9 to 15), compatibility rules | Replay format 7, binary brain format 15 | 2 (was `replay-v5.md`; repeated in replay-v11) |
| [replay-v11.md](replay-v11.md) | Byte layouts: the replay file (`UAEREPL1`, formats 1 to 11: decision, mode, perception, life, squad and routine records, life events, the resident state words) and its re-check, the binary brain (`UAEBRN01`, formats 9 to 18, with the squad, routine and planner sections), compatibility rules | Replay format 11, binary brain format 18 | 3 (continues `replay-v7.md`) |
| [replay-v12.md](replay-v12.md) | Replay format 12: the `RECT` think record (an `ekt_think` call with candidates, outcomes, fixed-point rows, chosen candidates, modes and life) and its re-check; an addendum to the replay document of formats 1 to 11 | Replay format 12 | 1 |
| [replay-v13.md](replay-v13.md) | Replay format 13: compact frames (each record XORed with the previous one of its kind and coded sparsely), key frames, the upgrade and expand paths; an addendum that keeps every record of format 12 | Replay format 13 | 3 |
| [perception-v1.md](perception-v1.md) | The perception and memory helpers (`ekt_memory_*`): their structures word by word, vision, hearing, the suspicion meter, the rings, the outputs and how they are written into rows | Perception 1 | 1 |
| [snapshot-v1.md](snapshot-v1.md) | The rollback snapshot of `ekt_snapshot` / `ekt_restore`: what it holds, its byte layout and checks | Snapshot 1 | 1 |
| [sync-v1.md](sync-v1.md) | The sync trace file (`.ekitsync`, `EKITSYNC`) that `ekt_sync_write` produces, its record kinds, its checks, and EKIT-SYNCHASH v1 (the tick and channel hashes) | `.ekitsync` 1, SYNCHASH 1 | 1 |
| [aihash-v1.md](aihash-v1.md) | EKIT-AIHASH v1, the lockstep hash of a tick's decisions (`ekt_decisions_hash`) and of the life table (`ekt_life_hash`) | AIHASH 1 (frozen; section 4 adds attribution hashes) | 2 |

The [conformance suite](../conformance/README.md) turns these documents into
test vectors: inputs and the reference engine's exact outputs. An
implementation conforms when it passes every vector of the suite version it
claims (`certify` runs them and writes a report). Suite **2.6.0** goes with
the revisions in the table above. [replay-v7.md](replay-v7.md) (revision 2,
replay format 7, binary brain format 15) stays as the format-7 document,
because the suite manifest and vector descriptions name it; every part of
it is repeated in replay-v11.

What the squad, routine and planner lines do to a decision is not yet in
decision-math-v3, and suite 2.6.0 has no vector of them, of replay formats
8 to 11, or of a non-empty brain format 16 to 18 section; for those the
reference engine's behaviour (and its golden replays) is normative.
AIHASH v1's life hash gains three words for a resident with planner state;
replay-v11 section 1.5 states them, aihash-v1 does not yet.

## Status and authority

This repository's engine is the **reference implementation**. Where a
document and the reference engine disagree, the disagreement is a bug in one
of them and is fixed by a new document revision or suite version; until then
the reference engine's behaviour, as captured in the conformance vectors, is
normative. Fatelock maintains the specifications, the conformance suite and the
"Fatelock Verified" mark (see the [conformance README](../conformance/README.md#the-verified-mark));
anyone may implement them.

## Conventions

* **MUST**, **MUST NOT**, **SHOULD** and **MAY** are used as in RFC 2119.
* `f32` is IEEE 754 binary32 and `f64` binary64. Every `f32` operation is
  rounded to nearest, ties to even, unless a document says otherwise.
* Integers are unsigned unless stated; `u32` arithmetic that cannot overflow
  is written plainly, wrapping and saturating arithmetic is called out.
* `NO_ID` is `0xFFFFFFFF` (`u32::MAX`, `EKT_NO_ID`): "no verb / target /
  waypoint / goal / mode".
* Byte layouts are little-endian.
* Pseudo-code is Rust-like. `a[i..j]` is a half-open range; loops run in
  increasing index order, and **that order is normative wherever floats are
  accumulated**.
* "The reference engine" is `ekit-core` and the `ekt` C library of this
  repository at the version that publishes the suite.

## Versioning

Two numbers are kept apart:

* **The version of the thing a document fixes** is part of the file name:
  `brain-v1` is brain language 1, `decision-math-v3` decision math 3,
  `replay-v11` replay file format 11 (with binary brain format 18),
  `perception-v1`, `aihash-v1`. When the thing gets a new
  version that changes how existing input is read or decided, the document
  gets a new file (the old one stays as long as readers must support the old
  version). When the thing only grows (a new keyword at a higher feature
  level, a new replay format that readers add to the ones they read), the
  file is renamed only if its name carries the format number, as `replay-v5`
  became `replay-v7` and `replay-v7` became `replay-v11` (the old name is
  kept while the conformance manifest names it).
* **The document revision** counts edits of one document. Each document
  ends with a revision history table naming the suite version each revision
  goes with. Revision 2 of every older document goes with suite 2.0.0;
  suites 2.1.0 and 2.2.0 changed no document; 2.3.0 added decision-math
  section 14a and a note in brain-v1 section 6.2 (revision 3 of both);
  brain-v1 revision 6 and replay-v11 go with suite 2.6.0, whose vectors
  they describe without changing them.

What each version means:

* **Brain language** (`brain-v1`): a new keyword raises the feature level a
  brain declares with `min_format` (now 18); the language version changes
  only if existing text changes meaning (it has not).
* **Decision math** (`decision-math-v3`): bumped whenever any change could
  alter a decision's bits for the same inputs. It is written into every
  replay file. Considerations scoring and modes did not bump it: a brain
  without them decides exactly as before.
* **Replay format** (`replay-v11`) and **binary brain format** (18): bumped
  when bytes change. Readers keep reading the older formats listed.
* **Perception** (`perception-v1`) and **AIHASH** (`aihash-v1`, frozen).
* **Conformance suite** (`suite_version` in `conformance/manifest.json`):
  semantic versioning; a new vector is a minor bump, a changed expected
  output follows a decision-math bump, a change of the vector format (new
  fields an implementation must check) is a major bump. 2.0.0 changed the
  vector format (candidate rows carry the mode fields, traces the mode
  fields, think calls the expected modes, new kinds `hash` and
  `perception`). 2.1.0 removed the `checks` kind (the Workbench's `.checks`
  vectors moved to the Workbench). 2.2.0 re-recorded the vectors at brain
  format 18 / replay format 11 with every expected decision unchanged.
  2.3.0 added vectors for the options of `ekt_think` (new optional call
  fields; older vectors unchanged). 2.4.0 re-recorded the vectors at brain
  format 19 (the source map) and added each brain vector's `brain_hash`;
  every expected decision unchanged. 2.5.0 added replay vectors of format
  12 (think records); older vectors unchanged apart from their
  `suite_version`.

## Revision history (this README)

| Revision | Suite | Changes |
|---|---|---|
| 1 | 1.0.0 | Brain-v1 r1, decision-math-v3 r1, replay-v5 r1; an appendix listed the engine features not yet specified (considerations, desync kit, semantic lint, modes, per-tick hash, perception and memory). |
| 2 | 2.0.0 | Every pending extension is in the engine and now specified: considerations and modes in brain-v1 r2 and decision-math-v3 r2, declared ranges and lint codes in brain-v1 r2, perception and memory in perception-v1 and replay-v7 (format 7), the per-tick hash in aihash-v1, the desync kit's replay digest in replay-v7 section 1.4. The appendix is gone. Not specified: engine features with no effect on decisions or files (the console hooks, release packaging), and anything not yet merged on the reference engine. |
| 3 | 2.1.0 | The Workbench's `.checks` language is no longer specified here: the Workbench is a separate product, and its checks vectors moved to the Workbench. The engine documents are unchanged. |
| 4 | 2.2.0 | Vectors re-recorded for brain format 18 / replay format 11: binary brains (and the brain inside every replay file) are format 18 bytes, the too-new refusals moved to 19; decisions unchanged. The documents are unchanged and do not yet describe brain formats 16 to 18 or replay formats 8 to 11. |
| 5 | 2.3.0 | Decision-math r3 and brain-v1 r3: the options of the 1.0 args call `ekt_think` (fixed-point rows, candidate scoring, action outcomes, row ranges). No format or decision-math version changed. |
| 6 | 2.4.0 | Brain-v1 r4 (section 18: brain hash, source map, binary brain format 19) and the new snapshot-v1. Binary brains in the vectors are format 19; decisions unchanged. |
| 7 | 2.5.0 | The new replay-v12 (replay format 12, the `RECT` think record). |
| 8 | 2.5.0 | The new sync-v1: the `.ekitsync` sync trace file and EKIT-SYNCHASH v1, described as shipped. No format, vector or decision changed. |
| 9 | 2.6.0 | The new replay-v13: replay format 13, compact recordings (the reference writer's format for every log with a record). |
| 10 | 2.6.0 | Brain-v1 r6 (feature levels 16 to 18: squad lines, routines, the planner; sections 19 to 21) and the new replay-v11 (replay formats 8 to 11, binary brain formats 16 to 18); replay-v7 stays as the format-7 document. They describe what the engine already writes: no format, vector or decision changed. Decision math for the new lines is not yet specified. |
