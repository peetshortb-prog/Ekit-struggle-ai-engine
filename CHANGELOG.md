# Changelog

## Unreleased

- Semantic lint: `range <feature> <lo> <hi>` / `target_range` header lines
  declare what the game sends (no decision changes; text form only), and
  `ekt_brain_lint` gains `never-legal`, `never-wins`, `curve-range`,
  `saturating-weights`, `idle-style`, `twin-actions` and `idle-variety`.
  Every message about a line names it (`line 12: ...`). No ABI change.
- `scoring = considerations`: bounded, multiplicative ("infinite axis")
  scoring. Each action scores `weight * product of its considerations`, each
  a curve output clamped to 0..1 with Dave Mark's compensation for their
  number; the best score wins, or with `temperature > 0` a softmax of
  `score / temperature` drives `variety`. Opt-in; utility brains decide bit
  for bit as before. Brain format 14 (older brains still load); decision
  math unchanged (3). New golden replay
  `tests/golden/battle-considerations.ekreplay`.
- `ekt_explain_row`: every term behind every verb's score, the engine's own
  probability and decision, for debuggers.
- `variety = N` with a per-row `variety_seed`: pick among the N most likely
  verbs, bit-identically everywhere (seed 0 keeps the best verb).
- Brain composition: `include`, `const` / `$NAME`, `override action`.
- Per-NPC parameters: `feature <f> <w> [curve ...] times <param>` multiplies
  a feature by another feature the game supplies per NPC (`bravery`,
  `caution`), so one brain plays many personalities. Brain format 13 (older
  binary brains still load).
- `ekt_brain_name` / `ekt_brain_name_count`: every name a brain holds (verbs,
  features, styles, target features, events, goals, input columns) by kind
  and index, so a binding can name a decision's `action_id`.
- `ekt_brain_lint`: lines that load fine but a call may not use (`remember` and
  goals on a plain think call, features nothing weighs, unused events).
- `ekt_thinker_think_compact`: a batch as flat arrays of 96-byte rows plus
  only the targets, waypoints and legal verbs each NPC has (208 bytes for an
  NPC with 3 targets instead of 1,156), deciding bit for bit as full rows.

## 0.1.0 (first public release)

- C ABI 1, frozen: every struct ends in reserved words; one function per job;
  every call that can fail returns a status. See README "C ABI 1".
- Brain language: response curves, `consider` vetoes, per-verb `switch_cost` /
  `keep_bonus`, `min_commit` / `cooldown`, curves on target lines, `events` and
  `remember` (memory), styles, goals with plans. `min_format` (was `min_abi`).
- Deterministic CPU thinker: same decisions, bit for bit, on Windows, macOS and
  Linux, x86_64 and ARM, proven in CI by golden replays (older replay formats
  included).
- Up to 32 targets and 64 legal verbs per NPC; budgeted crowds; squads; hot-swap;
  replay and training logs.
- Experimental: GPU tensor engine and GPU thinker; `ekt-host` helper process.
