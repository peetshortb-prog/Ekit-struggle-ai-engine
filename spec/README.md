# Ekit specifications

Ekit (to be renamed Fatelock) decides what game characters do: one text
**brain** per role, the same decision bits on every machine, behind a C ABI.
These documents specify everything another implementation needs to make the
same decisions as this engine, bit for bit:

| Document | What it fixes | Version |
|---|---|---|
| [brain-v1.md](brain-v1.md) | The text brain language: lexical rules, grammar (EBNF), every keyword, limits, errors, `min_format`, composition (`include`, `const`, `override action`), the observation adapter | Brain language 1, feature level (`min_format`) 13 |
| [decision-math-v3.md](decision-math-v3.md) | How a decision is computed: scores, curves, the engine's `exp` (bit-exact), softmax, targets, waypoints, the supervisor, variety, ties, NaN and infinity, the life path (goals, plans, memory), float-mode requirements | Decision math 3 (`DECISION_MATH_VERSION`) |
| [replay-v5.md](replay-v5.md) | Byte layouts: the replay file (`UAEREPL1`, formats 1 to 5) and the binary brain (`UAEBRN01`, formats 9 to 13), compatibility rules | Replay format 5, binary brain format 13 |
| [checks-v1.md](checks-v1.md) | The Brain Workbench's `.checks` language: designer rules checked against recorded battles | Checks 1 |

The [conformance suite](../conformance/README.md) turns these documents into
test vectors: inputs and the reference engine's exact outputs. An
implementation conforms when it passes every vector of the suite version it
claims (`certify` runs them and writes a report).

## Status and authority

This repository's engine is the **reference implementation**. Where a
document and the reference engine disagree, the disagreement is a bug in one
of them and is fixed by a new document or suite version; until then the
reference engine's behaviour, as captured in the conformance vectors, is
normative. Ekit maintains the specifications, the conformance suite and the
"Ekit Verified" mark (see the [conformance README](../conformance/README.md#the-verified-mark));
anyone may implement them.

## Conventions

* **MUST**, **MUST NOT**, **SHOULD** and **MAY** are used as in RFC 2119.
* `f32` is IEEE 754 binary32 and `f64` binary64. Every `f32` operation is
  rounded to nearest, ties to even, unless a document says otherwise.
* Integers are unsigned unless stated; `u32` arithmetic that cannot overflow
  is written plainly, wrapping arithmetic is called out.
* `NO_ID` is `0xFFFFFFFF` (`u32::MAX`, `EKT_NO_ID`): "no verb / target /
  waypoint / goal".
* Byte layouts are little-endian.
* Pseudo-code is Rust-like. `a[i..j]` is a half-open range; loops run in
  increasing index order, and **that order is normative wherever floats are
  accumulated**.
* "The reference engine" is `ekit-core` and the `ekt` C library of this
  repository at the version that publishes the suite.

## Versioning

Each document carries the version of the thing it fixes, and each is bumped
on its own:

* **Brain language** (`brain-v1`): a new keyword raises the feature level a
  brain declares with `min_format` (now 13); the language version changes
  only if existing text changes meaning.
* **Decision math** (`decision-math-v3`): bumped whenever any change could
  alter a decision's bits for the same inputs. It is written into every
  replay file.
* **Replay format** (`replay-v5`) and **binary brain format** (13): bumped
  when bytes change. Readers keep reading the older formats listed.
* **Checks** (`checks-v1`).
* **Conformance suite** (`suite_version` in `conformance/manifest.json`):
  semantic versioning; a new vector is a minor bump, a changed expected
  output follows a decision-math bump.

## Appendix: pending extensions

Open pull requests on the reference engine extend the language and the
decision path. **None of them is part of these specifications** until it is
merged and the documents and the suite are revised; an implementation MUST
NOT enable them under the versions above. They are listed so implementers
can plan:

| PR | Extension | What it would add | Likely spec impact |
|---|---|---|---|
| #72 | Bounded "considerations" scoring | `scoring = considerations`, `temperature`, per-action `weight`; score = `weight * prod f(c_i)` with Dave Mark's compensation factor, curves clamped to 0..1, fixed multiplication order | New scoring mode in brain-v1 and decision-math (a decision-math bump), new binary fields |
| #76 | Declared feature ranges and semantic lint | `range <feature> lo hi`, `target_range`; text-only annotations (not in the binary brain, not part of brain equality) and new lint codes | brain-v1 header lines; no decision change |
| #78 | Brain modes | `modes = ...`, `transition A -> B when <cond> [after N pulses]`, `mode` blocks narrowing legal verbs, choosing a style, adding biases, `min_stay` hysteresis | New grammar, per-NPC mode state, a decision-math bump |
| #80 | Perception and memory helpers | `ekt_memory_*`: suspicion meter, last-known positions, stimulus ring, searched cells; written as feature columns before the think call | New C entry points and their own determinism rules (no change to the decision itself) |
| #79 | Per-tick AI state hash | `ekt_decisions_hash` (EKIT-AIHASH v1, integer-only 64-bit), `ekt_life_hash`, `ekt_life_copy` for rollback | A hash specification; new conformance vectors for hash values |
| #75 | Desync-check kit | C and Rust tools that re-decide golden replays through the C ABI with and without flush-to-zero, an FTZ probe, `ekt_replay_digest_file`, committed digests | The certify tool's desync checks would grow to run it; replay digests as vectors |
