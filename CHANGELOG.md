# Changelog

## Unreleased

- More targets for the determinism promise, with a tier table in README
  ("Platforms"). Tier 1 (golden battles re-decided in CI to the x86_64
  digests): Linux ARM64 (`ubuntu-24.04-arm`) and WebAssembly
  (`wasm32-wasip1` under wasmtime, plus a wasi-sdk C program through the C
  ABI), next to Linux x86_64, macOS ARM and Windows. Tier 2 (CPU-only
  library built in CI): `wasm32-unknown-unknown`, `aarch64-linux-android`
  and `aarch64-apple-ios` (non-blocking job). Releases add Linux ARM64 and
  CPU-only Android, iOS and WebAssembly archives.
- NaN bits: a row whose weighted sum overflows now hands out one canonical
  NaN (`0x7fc00000`) in `row_scores` on every platform (x86 made
  `0xffc00000`, ARM `0x7fc00000`); decisions never depended on NaN bits and
  no golden digest changed. `ekit_core::dmath::canonical_nan`.
- `wasm32-unknown-unknown` has no clock: `measured_cpu_ns` is 0 there and a
  time budget is not enforced (before, `Instant::now` panicked).
- C example `replay_check.c`: re-decide replay files through the C ABI.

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
