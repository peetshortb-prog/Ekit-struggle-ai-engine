# Changelog

## Unreleased

- Replays of life (replay format 8): `ekt_replay_record_life` records an
  `ekt_thinker_think_life` call with its pulse, each row's resident and
  every resident's whole state before and after the call
  (`ekt_life_save_rows`, `EKT_LIFE_ROW_WORDS` = 34 opaque words; core
  `LifeTable::row_words` / `set_row_words`), plus the rows' modes when
  given; `ekt_life_push_event_recorded` and `ekt_life_clear_recorded` record
  the events between calls. `ekt_replay_check_file` / `ReplayFile::replay`
  re-decide each life call from its recorded state and compare decisions,
  modes and every resident's state after the call bit for bit, and run
  life forward through the recorded events to count calls that start from
  a state the record before does not explain (an unrecorded event, or calls
  missing in between). `EktReplayReport` gains `first_mismatch_kind`
  (`EKT_REPLAY_MISMATCH_*`), `life_records`, `unrecorded_life_records` and
  `first_unrecorded_life_record` from its reserved tail (size unchanged). Every record re-decides without the ones before it, so
  `ekt_replay_write_last` (the last N calls of a log) and
  `ekt_replay_trim_file` (core `trim_replay`, `ReplayLog::to_bytes_last`)
  trim any file at any call: the plugins' crash dumps no longer parse the
  record layout. Core: `ReplayRecord::life` (`LifeCall`) and `::life_ops`
  (`LifeOp`), `resident_info`. Logs without life are still written as
  format 7 or 6; formats 1 to 7 load and re-decide unchanged (every golden
  digest unchanged). New golden `tests/golden/battle-life.ekreplay`. C ABI
  stays 1 (functions and constants added, reserved words given meaning);
  brain format and decision math unchanged.
- Perception and memory (optional helpers, outside the think call): a
  per-NPC memory table (`ekt_memory_create`/`_destroy`/`_reset_row`, fixed
  capacity, no per-pulse allocation) holding a suspicion meter, the
  last-known target position and its age, a ring of 8 recent stimuli
  (sight, sound, damage), 16 searched grid cells with decay and 8 known
  characters with familiarity and threat. `ekt_memory_perceive` takes the
  game's raw world facts (`EktPerceiveInput`: position, facing, hearing,
  damage, up to 4 targets with light, cover and the game's own occlusion
  raycast; `EktNoiseEvent`s) and computes `suspicion`, `seen`,
  `seen_player`, `last_seen_age`, `last_seen_dist`, `heard_noise`, `hurt`,
  `searched_nearby`, `has_last_known` and `max_threat`;
  `ekt_memory_write_features` writes them into the raw rows through
  adapter fields named `perceive.<output>` (`ekt_memory_bind`; a misspelt
  one is an adapter error), and `ekt_memory_write_target_features` writes
  `familiarity` and `threat` target features. Vision cone by dot product
  against given cosines, hearing by squared distance, decay by a constant
  factor (`ekt_memory_half_life_decay`, via dmath), values below a floor
  stored as exact 0: only exact IEEE operations, the same bits everywhere.
  `ekt_memory_propose_search` / `_fill_search` rank the game's search spots
  around the last-known position, skipping searched cells, nearest first.
  `ekt_perceive_vision` / `_hearing` expose the formulas alone;
  `ekt_memory_view`, `_stimulus`, `_known_target`, `_mark_searched`,
  `ekt_perception_output_name`. Replay format 7:
  `ekt_memory_perceive_recorded` stores each perceive call's inputs and
  the memory before it, and `ekt_replay_check_file` re-perceives, checks the
  written features bit for bit and re-decides (logs without perception
  are still written as format 6). `examples/stealth_guard_perception.brain`
  (+ `.adapter`), `examples/companion_perception.brain`, the golden replay
  `tests/golden/battle-perception.ekreplay` and a 10,000-pulse decay digest
  checked on every CI platform. New `CoreError::InvalidInput`. C ABI stays
  1 (functions and structs only added); decision math unchanged (3); every
  existing golden digest unchanged.
- Modes (brain format 15): `modes = unaware, suspicious, alert` names an
  NPC's states (the first is the initial one); `transition <from|*> -> <to>
  when <feature> <op> <n> [and ...] [after <n> pulses]` (or `when
  interrupt`) moves between them, tried in file order once per pulse before
  scoring, first match wins; `mode <name>` blocks narrow the legal verbs
  (`legal`), pick a style (`style`), add `bias <verb> <n>` and hold the NPC
  (`min_stay`, which interrupt transitions ignore). Works under both
  scoring modes. The game keeps the mode in two once-reserved candidates
  words (`mode_id`, `mode_age_pulses`; zeros = a fresh NPC, and a brain
  without modes needs zeros) and reads the new one with
  `ekt_thinker_modes` (`EktModeState`) after any plain, life, compact,
  threaded or GPU call. Traces and `ekt_explain_row` report the mode and
  the transition (`EktTraceEntry.mode_id` / `mode_from_id` /
  `mode_transition`, `EktExplainReport.mode_*`, `EktExplainVerb.mode_term`,
  all once reserved words); `ekt_explain_mode` says why a transition fired
  or did not. `ekt_brain_mode_id`, `EKT_NAME_MODE`. Replay format 6:
  `ekt_replay_record_modes` stores each row's mode and the check re-decides
  it bit for bit (older files still load). New lints `unreachable-mode`,
  `mode-no-legal`, `mode-no-exit`, `min-stay-exit`, `mode-condition-range`,
  `idle-mode-bias`. `examples/stealth_guard_modes.brain` and the golden
  replay `tests/golden/battle-modes.ekreplay`. C ABI stays 1 (struct sizes
  unchanged, functions only added); decision math unchanged (3); every
  existing golden digest unchanged.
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
