# Changelog

## Unreleased

- Console hooks (docs/consoles.md). `ekt_set_allocator` routes every heap
  allocation of the library (the C ABI, ekit-core and `std`, through a
  `#[global_allocator]` in the C library) to the game's malloc / realloc /
  free callbacks with alignment and a user pointer; it must come first and
  returns the new `EKT_STATUS_ALLOCATOR_LOCKED` (15) once the library has
  allocated. `ekt_memory_stats` reports bytes live and peak, allocation and
  free counts. `ekt_set_log_callback` / `ekt_set_log_level`: the library
  never prints; caught panics (which `std`'s hook used to print to stderr),
  failing calls' messages and, in GPU builds, wgpu's `log` output go to the
  game's sink. `ekt_set_clock`: the game's clock for `measured_cpu_ns` and
  time budgets (`ekit_core::clock::set_clock_source`). Buffer twins of the
  path calls: `ekt_replay_write_memory`, `ekt_replay_check_memory`,
  `ekt_train_write_memory`, `ekt_train_memory`. Feature `console` on
  `ekit-ffi` (CPU-only, refuses `gpu`/`remote`, no OS clock via the new
  `ekit-core` feature `external-clock`) and profile `console` (release with
  `panic = "abort"`). New tests: zero allocations per decision call through
  the C ABI after warm-up (`alloc_hooks`), every entry point catches panics,
  caught panics print nothing, memory images equal the files; C example
  `console_smoke.c` (custom allocator, log sink, clock) runs in CI on Linux
  (also against the console library), macOS and Windows. C ABI stays 1 (new
  functions and a new status code only).
- Decisions no longer depend on the host thread's CPU float modes: every
  decision call and worker thread runs with IEEE defaults (no flush-to-zero,
  no denormals-are-zero, round-to-nearest) and restores the host's modes on
  return (x86_64 MXCSR, AArch64 FPCR). Game hosts that set FTZ/DAZ for speed
  used to get different bits wherever a value was subnormal.
- Docs split: a short README, a 10-minute quickstart, a designer guide, an
  integration guide, the determinism contract and a "when not to use" page
  under `docs/`. Release archives include `docs/`.
- Brain gallery (`gallery/`): ten ready-to-use role brains with adapters and
  READMEs (RTS worker, squad soldier, archer, cavalry, town guard, villager
  routine, faction ruler, companion, wildlife, boss phases), an index, and a
  contribution guide. `tests/gallery.rs` lints every one, checks supervisor
  safety and thread determinism, and fails on any verb that never wins over a
  seeded sweep. MIT OR Apache-2.0, like the engine.
- `scoring = considerations`: bounded, multiplicative ("infinite axis")
  scoring. Each action scores `weight * product of its considerations`, each
  a curve output clamped to 0..1 with Dave Mark's compensation for their
  number; the best score wins, or with `temperature > 0` a softmax of
  `score / temperature` drives `variety`. Opt-in; utility brains decide bit
  for bit as before. Brain format 14 (older brains still load); decision
  math unchanged (3). New golden replay
  `tests/golden/battle-considerations.ekreplay`.
- More targets for the determinism promise, with a tier table in
  `docs/determinism.md` ("Platform tiers"). Tier 1 (golden battles
  re-decided in CI to the x86_64 digests): Linux ARM64 (`ubuntu-24.04-arm`) and WebAssembly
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
- Desync-check kit: `crates/ekit-ffi/examples/c/desync_check.c` (C99, only
  libekt) and the `desync_check` example (Rust) re-decide the golden battles
  on any target, again with flush-to-zero where the CPU allows, run an FTZ
  probe, and print a PASS/FAIL report with the platform and an
  `EKIT-DESYNC v1` summary line (`docs/desync-check.md`). CI runs both on
  Linux, Windows and macOS. The golden digests moved to
  `tests/golden/digests.txt`, read by the test and the kit.
- `ekt_replay_digest_file` (new function, ABI unchanged): `ekt_replay_check_file`
  plus the FNV-1a digest of every re-decided decision
  (`ekit_core::decisions_digest`, `replay_file_with_digest`).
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
- Coverage-guided fuzzing (`fuzz/`, cargo-fuzz) of every parser of untrusted
  input, run in CI. Fixes from it: a brain text is at most 1 MiB
  (`MAX_BRAIN_TEXT_BYTES`) after `include` and `const`, a `const` value at
  most 64 bytes; `include` and the file loaders read only regular files
  (`include /dev/zero` ran out of memory, a FIFO hung); `override action` is
  linear (a long override block was quadratic).

## 0.1.0 (unreleased)

What the first public release will contain, together with the list above.
No version has been tagged yet.


- C ABI 1, frozen: every struct ends in reserved words; one function per job;
  every call that can fail returns a status. See docs/integration.md
  "Stability: C ABI 1".
- Brain language: response curves, `consider` vetoes, per-verb `switch_cost` /
  `keep_bonus`, `min_commit` / `cooldown`, curves on target lines, `events` and
  `remember` (memory), styles, goals with plans. `min_format` (was `min_abi`).
- Deterministic CPU thinker: same decisions, bit for bit, on Windows, macOS and
  Linux, x86_64 and ARM, proven in CI by golden replays (older replay formats
  included).
- Up to 32 targets and 64 legal verbs per NPC; budgeted crowds; squads; hot-swap;
  replay and training logs.
- Experimental: GPU tensor engine and GPU thinker; `ekt-host` helper process.
