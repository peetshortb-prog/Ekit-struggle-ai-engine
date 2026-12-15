# Changelog

## Unreleased

- **Side-array target features (4 to 16, Brain format 20), `ekt_explain_target` (experimental), and Replay format 15:**
  - `target_features` now supports `1..=16` entries (`MAX_TOTAL_TARGET_FEATURES = 16`, `MAX_SIDE_TARGET_FEATURES = 12`, `lint::format_needs` level `20`); brains declaring `<= 4` target features continue emitting binary format 19 and producing bit-identical outputs (`DECISION_MATH_VERSION = 3`, `EktNpcCandidates` = 1156 B, `EktCandidate` = 32 B, `EktWhy` = 1216 B, `ekt_core.h` = 39 functions). Brains with `5..=16` target features emit binary format 20, with `STYLE_SLOT_TARGET_EXT = 0x1f00` for `k = 4..15` avoiding collision with `STYLE_SLOT_BIAS` (`0x1fff`).
  - `EktTargetFeaturesExtra` (`#[cfg(not(ekt_core_h))]`, core type) replaces `EktThinkArgs.reserved2[0]` (`target_features_extra`, plus `target_features_extra_pad` on 32-bit; remainder renamed `reserved3: [u64; 4]`) and Rust `ExtraTargetFeatures` / `ThinkArgs::with_extra_target_features`. `EKT_THINK_OPTION_TARGET_SIDE` (32) marks calls passing extra target features; active non-finite slot/candidate extra features trigger `RowStatus::Nonfinite` and `rows_nonfinite`.
  - Per-target explain (experimental, game request 3): `ekit_core::explain::explain_target` and experimental C API `ekt_explain_target` (`EktExplainTarget`, `EktExplainTargetFeature`, `EktExplainTargetReport` in `ekt_experimental.h` only; `EktWhy::reserved_tail` kept untouched) return each target feature's raw value, curve response, weight, and contribution summing to `EktWhyVerb::target_term`.
  - Replay format 15 (`spec/replay-v15.md`): extends `RECT` with `THINK_TARGET_SIDE = 256`, an 18-word extended head (`w[16..18]`), `row_extra_features` and `cand_extra_features` (`MAX_SECTIONS = 18`); logs without side target arrays keep format 14 or 13; `EKT_REPLAY_RECORD_TARGET_SIDE = 2048` marks omitted side arrays in `EktReplayCall::left_out`. Conformance suite 2.8.0 (245 vectors).
- **Composable `ThinkArgs` squad/routine, `SharedTokenBoard`,
  `Candidate::token_slot_id`, and `write_why_summary` (Replay format 14):**
  - `ThinkArgs::squad` and `ThinkArgs::routine` combine squad roles/tokens,
    `SharedTokenBoard` cross-brain `per_target` claiming, and routine needs
    and orders into one `CpuThinker::think` call (`CpuThinker::think_squad_shared`
    for direct squad callers; `think_range` rejects squad/routine batches).
  - `Candidate::token_slot_id` reuses the existing 32-bit slot at byte
    offset 28 of `Candidate` (`EktCandidate::reserved` in C ABI; `0` preserves
    `id`, non-zero keys 1-to-1 per-target claims across shared squad pools and
    is rejected on non-squad calls). Frozen 1.0 C ABI sizes (`EktCandidate` = 32 B,
    `EktNpcCandidates` = 1156 B) and `DECISION_MATH_VERSION` (= 3) are unchanged.
  - `ekit_core::explain::write_why_summary` formats concise multi-line human
    explanations from a `Why` snapshot (`no_alloc` / `core::fmt::Write`).
  - Replay format 14 (`spec/replay-v14.md`): extends format-13 compact `RECT`
    frames with `THINK_SQUAD` (64) and `THINK_ROUTINE` (128), a 16-word
    extended head (`w[12..16]`), `SharedTokenBoard` claims, and 16-section
    frame encoding. Logs without squad/routine `RECT` options continue writing
    format 13 (`COMPACT_FORMAT`); formats <= 13 continue rejecting `flags >= 64`.
    Conformance suite 2.7.0 (238 vectors).
- **Sync tracer: plain verdicts, text imports, a command line** (tool side
  only: no C API, header or `.ekitsync` format change). The
  first-divergence report gives a verdict on its second line, after
  `DESYNC at tick ...`: `not the AI: game state
  channel 'physics' differs first, field 'vy' (A 1.5, B 1.25)`, or `the AI:
  decision channel 'ai' differs first, entity 7, field 'action'`, and a
  line saying why (a channel holding Fatelock decision or AI-hash records is
  the AI's, any other channel with records is game state, a channel with
  none in either file is unknown). An AI verdict says everything recorded
  before it agrees only when game state was recorded in both files at or
  before the divergent tick; otherwise it says the cause may be upstream. Rust: `Culprit`,
  `Divergence::verdict`, `Divergence::{culprit, field}`. New
  `EKIT-SYNC-TEXT 1` interchange (`SyncFile::from_text` / `to_text`,
  `channel <id|*> <name|-> [<fields>]`, header read in any case; `flags 2`
  canonicalises NaNs as a log does; a log's channel name the text form
  cannot carry is written unnamed) to bring in GGRS, Tickwise and Photon
  Quantum checksums, and `SyncFile::to_vec`.
  Field names from a text import live in memory only
  (`SyncFile::field_names`): a `.ekitsync` file stays version 1 and does
  not store them, so compare the text files to see them. New
  dependency-free `ekit-sync` command line (`diff`, `import`, `text`; exit
  0 same, 1 diverged, 2 bad input; UTF-8 text, a UTF-16 file is refused;
  `import` never overwrites) and `examples/ggrs_adapter.rs`, run in CI.
- **Reading a recording back** (experimental, game request 2):
  `ekt_replay_reader_open_file`, `ekt_replay_reader_open_memory`,
  `ekt_replay_reader_next` and `ekt_replay_reader_destroy` hand back each
  recorded call (inputs, NPC candidates, scored candidates, chosen indices,
  decisions before and after, report) in an `EktReplayCall`, for every
  replay format 1 to 14. `ekt_experimental.h` only; `ekt_core.h` and every
  format are unchanged. `docs/integration.md`, "Reading a recording back".
- **Recordings no longer store measured CPU time** (game request 4):
  every replay record writes the report's `measured_cpu_ns` as 0, so the
  same calls give the same file bytes. The format is unchanged (still 13);
  a replay never compared the field.

## 1.0.0-rc.1 (2026-11-13)

The first release candidate of 1.0: the frozen C ABI 1 and the 1.0 core
(`ekt_core.h`). Decision math 3, brain format 19, replay format 13 (this
release writes compact recordings; it reads formats 1 to 13). The libraries
are not code-signed yet; check downloads against `SHA256SUMS`.

What a user must know:

- The C ABI is frozen at 1; `ekt_core.h` is the 1.0 core (39 functions).
- Formats: brain 19, replay 13, decision math 3; replays of formats 1 to 13
  and binary brains from format 9 still load.
- Replays are compact: about 24 bytes a row per tick in a 10,000-unit battle.
- Every written replay ends with a SHA-256 checksum; a damaged file is refused.
- Lint names a `min_format` lower than the brain's lines need.

All changes:

- **Lint: a `min_format` below what the lines need is named.**
  - New lint code `min-format`: "line L: declares min_format N but uses
    <construct>, which needs M: set min_format = K (the highest level a line
    needs)", one warning per construct, through `ekt_brain_lint` as every
    lint code (no new function, no header change).
  - `ekit_core::lint::format_needs` lists every construct a brain uses with
    the level it needs and its line (spec/brain-v1.md section 14's levels,
    and 16 to 18 for squad, routine and planner lines), for tools such as
    the Workbench.
  - Five shipped brains now declare the level they need
    (`roles/guard_params`, `census/soldier`, `census/villager`: 8 -> 13 for
    `times`; two genre brains: 16 -> 17 and 18).
  - `sniper.brain` cannot: it inherits the sample brain's `min_format = 8`
    through `include` and cannot raise it after the included blocks.
- **Replay format 13 files carry a checksum.**
  - Without it, about 7 % of 1- to 8-bit flips fell in bytes nothing
    re-decides and were accepted as valid.
  - Every file the writer writes (`ekt_replay_write`, `_write_last`,
    `_write_memory`, `to_bytes`, `upgrade_replay`, the trims) now ends with
    a 48-byte `RECK` frame: the SHA-256 (the crate's own, no new dependency)
    of every byte before it, the header's `words` read as 0
    (`spec/replay-v13.md` section 2, revision 3).
  - The reader refuses a file whose checksum does not match ("checksum does
    not match: the file was changed or damaged after it was written"); a
    format-13 file without the frame still reads, and `expand_replay` gives
    older formats without it, as before.
  - Of 2,000 files with 1 to 8 flipped bits, none is accepted.
  - Recording costs the same; writing hashes the file (a full 1 GiB ring of
    10,000 rows, a 20 MB file: about 0.1 s more).
  - Conformance: the format-13 vectors are re-recorded with the frame, two
    new malformed vectors (`malformed-format13-checksum`, `-token-flood`),
    the generator's own decoder checks the frame; fuzz seeds re-copied, plus
    `compact13-battle-no-checksum` and `compact13-checksum-mismatch`.
- **How big a replay ring is, written down.**
  - `ekt_replay_create`'s header comment and `docs/integration.md` ("How big
    is a recording") now say that the whole ring is committed at create (a 1
    GiB ring: about 1 GiB and 0.2 s), give the bytes a recorded row takes
    per option (1,216 plain with 5 fields, 16 more for modes, 364 for a life
    call, ...) and how to size `capacity_bytes` (`ticks * (rows *
    bytes_a_row + 64)`: 88 ticks of 10,000 rows per GiB).
- **Third-party licence texts in the archive; build-only crates scoped out
  of the SBOM.**
  - The archive now holds `THIRD-PARTY-LICENSES.txt` (the licence and notice
    files of every crate whose code is linked into the library, read from
    the crates' own sources in the cargo registry: `bytemuck` and
    `thiserror` for the CPU-only build) and
    `THIRD-PARTY-LICENSES-rust-std.html` (the toolchain's notices for the
    statically linked Rust standard library), written by
    `scripts/third-party-licenses.py` from `cargo tree` and `cargo metadata`
    (no new tool); `check-archive.sh` requires them.
  - The SBOM marks proc-macro crates and what only they use
    (`bytemuck_derive`, `thiserror-impl`, `syn`, `quote`, `proc-macro2`,
    `unicode-ident`) as CycloneDX scope `excluded`, "build time only", and
    lists the Rust standard library as a required component.
  - The Windows DLL still has no version resource: see `docs/releasing.md`
    ("Not in the archive yet").
- **Writing a replay file never aborts.**
  - `ekt_replay_write` allocated its scratch (the previous record of each
    kind, the coded frame, a write buffer) with the infallible allocation
    calls, so a game allocator with little room left made the process abort
    ("memory allocation of 66096 bytes failed") instead of returning a
    status.
  - It now measures the scratch from the ring's records and reserves all of
    it from the allocator's answer before it opens the file: a refusal is
    `EKT_STATUS_CAPACITY_EXCEEDED` ("not enough memory to write the replay
    file") with the file untouched, and coding the frames then allocates
    nothing (a debug build checks it).
  - `ekt_replay_write_last` now streams its window from the ring the same
    way (same bytes as before, no whole-file image) and
    `ekt_replay_write_memory` reserves as it goes; both return the same
    status.
  - The header comment says what it allocates: 3.3 to 4.3 times the largest
    recorded call (40 to 52 MiB at 10,000 rows), whatever the ring holds.
  - Rust: `ReplayLog::try_to_bytes`.
- **The release archive stands on its own.**
  - It now ships the specs (`spec/`), `MEASUREMENTS.md`, `CONTRIBUTING.md`,
    the CLAs, the gallery, the census examples and the golden battles
    (`golden/`); a relative link to a file that stays in the repository
    (conformance vectors, fuzz seeds, Rust samples, the release process) is
    packed as text naming its repository path (`scripts/package-links.py`),
    so the archive has no dead link.
  - Every C and C++ example prints, in its first comment, the lines that
    build and run it from the archive's top folder, and the five that wrote
    to `target/` (`core_smoke`, `core_life`, `core_fixed_point`,
    `core_modes`, `think_cpu`) write to the current folder; `desync_check`
    finds `golden/` by itself; a CPU-only archive leaves out the four GPU or
    `ekt-host` examples.
  - `scripts/check-archive.sh` checks every link and builds and runs every
    shipped example with its own lines (16 and the quickstart program).
  - The archive is 9.8 MB.
  - `release.yml` now records the static link line in `BUILD-INFO.txt` too
    (`scripts/native-libs.sh`, shared with `build-release.sh`).
  - `spec/README.md` names suite 2.6.0.
- **`EktThinkReport.rows_nonfinite`: decided rows whose scores were not
  finite are counted, and every way of overflowing gets the note.**
  - The note `EKT_ROW_STATUS_NONFINITE` looked at the probabilities only, so
    a legal verb whose weighted sum overflowed to -inf (an input at -3e38)
    left a finite probability of 0 and no note, while +3e38 (a NaN row) had
    one; the note now covers a legal verb's logit too.
  - The count of such rows takes the first word of the report's reserved
    tail (`reserved_tail2[6]` is now `rows_nonfinite` and
    `reserved_tail3[5]`; size, alignment and every other offset unchanged; 0
    from an older library).
  - "Did this frame blow up?" is `rows_failed + rows_nonfinite ==
    batch_rows` (`rows_failed == batch_rows` passed while every NPC stood in
    its safe verb); the quickstart's check is now that test.
  - No decision changes and no golden changes; the work per row is one more
    `is_finite` in the loop that already set the note.
  - The hot-swap replay, which refuses a pair whose scores are not finite,
    now also refuses one whose sums overflow to -inf (its documented rule).
  - Not carried by the `ekt-host` protocol yet (0 from a remote call).
  - Rust: `ThinkReport` gained the field and its `reserved_tail2` is
    `reserved_tail3: [u32; 5]`.
- **The format-13 reader no longer allocates for words a file cannot hold**
  (`spec/replay-v13.md` section 3, "Bounds").
  - A hostile key frame whose section claimed `0xFFFFFFFF` words made of
    2-byte zero-run tokens was decoded token by token and refused only when
    the payload ran out: 134 MB for a 1 MB file, 4.3 GB for 32 MB.
  - Each section's `len` is now checked against what the rest of the payload
    can hold (its base plus 32 words a byte) before a word is decoded, a
    frame's first word against its marker, the record's length (from its
    head) against the frame's bytes, all frames against a 1 GiB cap (the
    largest ring, which `upgrade_replay` also keeps), and the record count
    frame by frame.
  - Such files are refused with no allocation over 1 KB.
  - `expand_replay` holds one copy of the records and reserves its output
    once.
  - Files the writer wrote read as before.
- **Replay format 13: compact recordings** (goal: under 100 bytes a row;
  `spec/replay-v13.md`).
  - A replay file stores each record as a frame: XORed with the previous
    record of its kind and coded sparsely, a key frame every 32 calls.
  - A synthetic 10,000-unit RTS battle takes about 24 bytes a row per tick
    instead of 1,216; the goldens 45 to 150; the worst case (every slot new
    every tick) stays the format-12 size.
  - The ring still holds plain records, so recording costs what it did;
    the frames are coded when the file is written, and `ekt_replay_write`
    streams them (88 ticks of 10,000 rows: about 0.33 s instead of 1.5 to 2 s).
  - No function, signature or struct changed: `ekt_replay_write` simply
    writes format 13 for a log with a record (an empty log is still the
    format-6 file the live-attach hello carries).
  - Readers read formats 1 to 13; `ekit_core::expand_replay` gives a
    format-13 file back in the format the older writer chose and
    `upgrade_replay` turns any older file into format 13 (the
    `replay_convert` example does both from a shell).
  - Conformance suite 2.6.0 (236 vectors, 14 new replay vectors); fuzz seeds
    under `fuzz/corpus/replay/compact13-*`.
- **Row status bands, and `EKT_ROW_STATUS_NONFINITE` (8).**
  - The header used to say "read every code of 8 or more as a failed row",
    which left no room for a note on a decided row.
  - Now: codes 8 to 15 are decided rows with a note, 16 and above failed
    rows.
  - Code 8 marks a decided row whose logits or score were not finite (finite
    features whose weighted sum overflows): the row got the supervisor's
    fallback with score 0, as before.
  - No decision changes, no new work per row (the thinker already flagged
    such rows for `nonfinite_rows`), not a failure, not refused by
    `EKT_THINK_STRICT`.
  - Rust: `RowStatus::Nonfinite` (an exhaustive `match` on `RowStatus` needs
    the new arm).
  - The quickstart now shows the "every row failed" test (`rows_failed ==
    batch_rows`).
- **An empty `ekt_think` or `ekt_think_range` succeeds.**
  - `batch_rows == 0`, or `row_count == 0` with `first_row <= batch_rows`,
    returns `EKT_STATUS_OK` with the report zeroed and `state_version`
    echoed, writes nothing else, accepts NULL arrays, and is not a tick (no
    tick check, no life pulse); `ekt_replay_record_think` records nothing
    for it.
  - It was `EKT_STATUS_SHAPE_MISMATCH`, and still is with `EKT_THINK_STRICT`
    or when an empty batch hands in input values.
  - The deprecated think calls are unchanged.
- **`EKT_THINK_STRICT` (flag bit 4 of `EktThinkArgs::flags`) and
  `EKT_STATUS_BAD_ROW` (20): refuse a call with a bad row.**
  - A row that would fail (status 1 to 5) or names a legal verb outside the
    brain (6) refuses the whole call before anything is decided; the message
    names the row, its `npc_id` and the reason, and decisions, the life
    table and the tick are left as they were.
  - `out_row_status` is still filled.
  - A row with no legal verb is not a failure; on `ekt_think_range` the flag
    refuses that range only.
  - For development builds: until now only the experimental
    `ekt_thinker_set_strict` did this.
  - Rust: `ThinkArgs::strict(true)` and `CoreError::BadRow`.
  - Without the flag nothing changes.
- **Recording a tick is about 25x faster.**
  - Each record call pushed its words into the replay ring one at a time,
    with a division per word.
  - Records are now copied in slices, wrapping at the end of the ring in at
    most two pieces.
  - The bytes are identical: the logs of the three record calls below,
    written before and after, have the same SHA-256, and every golden replay
    passes.
  - Measured with `cargo run --release -p ekit-core --example
    replay_record_bench` (new; 10,000 rows of the sample role into a 256 MiB
    ring, median of 40 ticks, three runs before and three after) on the
    laptop of `MEASUREMENTS.md` section 1.3, not idle: `record` 34.9-45.6 ms
    -> 1.4-1.6 ms per tick, `record_life` 46.1-46.7 -> 2.4-3.3 ms,
    `record_think` with candidates and outcomes 37.4-43.4 -> 1.7-2.2 ms.
  - The format, the files and `ekt_replay_write` are unchanged.
- **Docs and samples check every row, not only the call.**
  - The quickstart program, `core_smoke.c`, `core_modes.c` and
    `think_args.c` now check the report's `rows_failed` and read
    `out_row_status`: a call that returns `EKT_STATUS_OK` can still have a
    row that failed (an infinite input, a reserved word set) and kept its
    last decision.
- **Docs: when to record.**
  - `docs/integration.md` section 7 describes three recording workflows:
    hash every tick and record only a deterministic re-run after a mismatch;
    record the next N ticks on demand; record only some NPCs by re-thinking
    them on a spare thinker (not with a life table).
  - Its replay bullet now records `ekt_think` calls with
    `ekt_replay_record_think`.
- **Docs: `docs/lockstep.md` agrees with the 1.0 core.**
  - Its rollback table said the thinker needs no snapshot and copied the
    life table with `ekt_life_copy` (experimental); the thinker's last
    checked tick is state, and `ekt_snapshot` / `ekt_restore` hold it with
    the life table.
  - The page now shows the "state in your frame" step (restore from the
    previous frame, think, snapshot into this frame; `core_rollback.c`), the
    rule that each worker's thinker checks its own ticks (reset or restore
    each one), the frame cursor as game state, and hashes after `ekt_think`
    instead of the deprecated calls.
- **Docs: what a call reads from a row, and what `EKT_THINK_UNCHECKED` gives
  up.**
  - `docs/integration.md` lists every field a call reads per row, says the
    rows are caller-owned and may be updated in place, and names what goes
    unnoticed without the checks: a repeated or rewound tick, and rows out
    of order or listed twice (which changes decisions only with a life
    table, where a resident's second row sees its first row's goal pass).
  - It also gave the row as 1,140 bytes (1,156) and the core as 37 functions
    with `ekt_explain_row` (39, explanations through `out_why`).
- **Docs: bounding a frame with the 1.0 core.**
  - `docs/integration.md` ("Bounding a frame") shows a cursor of the game's
    own over `ekt_think_range`: a fixed number of NPCs per frame, the tick
    advancing every frame, the checks on, and each decided row the bits a
    whole-batch call writes that frame (new core-only C
    program `frame_budget.c`, run in CI).
  - A life batch is sliced as sub-batches on advancing pulses.
  - New example `frame_cost` prints the median and the slowest slice per row
    for seven shapes of call; one machine's numbers are in `MEASUREMENTS.md`
    section 1.5.
- New specification `spec/sync-v1.md`: the `.ekitsync` sync trace file
  (`ekt_sync_write`), its record kinds, every check a reader makes, and
  EKIT-SYNCHASH v1 with a worked example.
  - It describes the file as it has always been written; nothing about the
    format changes.
- **`EKT_THINK_RESET_TICK` (flag bit 2 of `EktThinkArgs::flags`): the first
  call after a loaded save or a new match may have any tick.**
  - The tick check refused a game that went back in time on purpose
    (`EKT_STATUS_TICK_NOT_ADVANCING`), and the workaround at hand,
    `EKT_THINK_UNCHECKED`, also drops the `npc_id` order check.
  - With the flag the call's tick is accepted whatever the last tick was and
    becomes the last tick; the order check still runs.
  - Set it once per thinker (each worker's first `ekt_think_range` too),
    never every tick.
  - It has no effect with `EKT_THINK_UNCHECKED`, changes no decision and is
    not recorded.
  - The other way is documented too: a snapshot taken right after
    `ekt_thinker_create` (`ekt_snapshot(thinker, NULL, NULL, ...)`) holds
    "no tick yet", and restoring it resets the check.
  - The refusal's message and the status's comment now name both.
  - Rust: `ThinkArgs::reset_tick(true)`.
- **`ekt_think` and `ekt_think_range` take exactly `batch_rows` rows of
  input.**
  - `inputs.len` (or `fixed_input_len`) must equal `batch_rows * row_stride`
    (`* feature_count` without an adapter); any other length is
    `EKT_STATUS_SHAPE_MISMATCH` and nothing is decided.
  - A longer buffer was accepted and its tail ignored, and a shorter one
    failed only the rows it missed: both usually mean the game's row width
    and the brain's disagree, which the call now says.
  - The deprecated think calls and replay re-decision are unchanged.
  - The conformance vectors are unchanged too: the second call of
    `think/args-fixed-q16` and `-q48` gives a short buffer, and a runner on
    the C ABI now checks that it is refused (`conformance/README.md`).
- **Behaviour change: `ekt_thinker_create` with `threads = 0` now means the
  calling thread only**, as `1` does (no thread is started, one workspace).
  - It meant one thread per core, so a zeroed setting or a forgotten
    argument started threads in a game whose engine forbids a library its
    own.
  - One per core (at most 64) is now asked for by name: `#define
    EKT_THREADS_PER_CORE 0xFFFFFFFFu`.
  - `2` to `64` are exact and larger values still mean 64.
  - A program that passed `0` to get one thread per core passes
    `EKT_THREADS_PER_CORE`; its decisions are the same bits either way.
  - The experimental `ekt_remote_brain_load_file` and
    `ekt_remote_slots_create` read `threads` the same way.
  - The Rust API (`CpuThinker::with_threads`) is unchanged.
- **`ekt_think` says what happened to each row, and gives each row's mode.**
  - Two reserved words of `EktThinkArgs` get a meaning (NULL, the zeroed
    default, is off and decides as before, bit for bit): `out_row_status`,
    one `EktRowStatus` code per row, and `out_modes`, one `EktModeState` per
    row.
  - Until now both needed a second, experimental call on the thinker
    (`ekt_thinker_row_status`, `ekt_thinker_modes`), so a program on the
    core alone could not run a brain with modes or tell which NPC failed.
  - `ekt_think_range` writes only its range's entries; neither array sets a
    `think_options` bit.
  - The struct keeps its size (256 bytes; 176 where pointers are 32 bits,
    where each new pointer is followed by a pad word that must be 0);
    `reserved2` is now 5 words at offset 216.
  - New core-only C program `core_modes.c`.
- The headers define `EKT_POINTER_32` where pointers are 32 bits and assert
  the 32-bit layout of `EktThinkArgs` too.
  - A layout check for another pointer width no longer leaves a stray `;`
    (strict C refused the header on a 32-bit compiler).
- `ekt.h` compiles as C11 with 32-bit pointers: the layout checks of
  `EktCensusBuffers` and `EktAllocator` (both hold pointers) asserted their
  64-bit sizes on every target.
  - The layout checks now pass on `i686-pc-windows-msvc`.
- **The 1.0 core list is final: 39 functions and one reserved slot.**
  - `ekt_core.h` was never in a release, so this is the last time functions
    can move without breaking anyone.
  - Five leave it (they stay in `ekt.h` and `ekt_experimental.h`, signatures
    unchanged): `ekt_replay_record`, `ekt_replay_record_life`,
    `ekt_memory_hash`, `ekt_brain_check_file` and `ekt_explain_row` with its
    `EktExplain*` structs.
  - Five existing functions join it: `ekt_replay_record_think` (records an
    `ekt_think` call with every option), `ekt_adapter_load_text`,
    `ekt_life_push_event`, `ekt_life_clear` and `ekt_life_save_rows`, with
    `EktRowStatus`, `EKT_LIFE_ROW_WORDS` and `EKT_NAME_MODE`.
  - The 40th slot is reserved for `ekt_sync_describe_channel`.
  - A program that includes `ekt.h` is not affected; one that includes only
    `ekt_core.h` and calls a function that left adds `#include
    "ekt_experimental.h"`.
  - In the core, why a row decided what it did is `EktThinkArgs::out_why`.
- `EktRowStatus` has a 32-bit `EKT_ROW_STATUS_RESERVED_MAX` (never written)
  and a rule for codes added later: an unknown code means the row kept its
  last decision, and a new failing code is 8 or above.
- `docs/api-1.0.md` says which parts of the brain language have experimental
  C calls in 1.0: the planner, the perception memory table and the
  `_recorded` life calls.
- New core-only C programs, built with `ekt_core.h` alone and run in CI:
  `core_life.c` (life events and a recorded life replay),
  `core_fixed_point.c` (Q16.16 rows, recorded), `core_memory_load.c` (brain
  and adapter from memory) and `core_rollback.c` (the AI snapshot kept in
  the game's saved frames).
  - `core_smoke.c` reads the why snapshot instead of calling
    `ekt_explain_row`.
- New check: every `ekt_*` function a comment in
  `ekt_core.h` names is a core function or is marked `(experimental)` where
  it is named.
  - A comment that named `ekt_thinker_set_threads`, which never existed, is
    fixed.

- **Large batches decide faster.**
  - One call over a large batch walked every row once per pass (about
    fifteen passes), so the rows left the cache between passes.
  - A call whose rows are independent (no life table, not a squad or routine
    call, not a strict thinker) now runs the passes over 256 rows at a time.
  - Decisions, reports, traces, row scores and why snapshots are
    bit-identical: every golden replay, the thread and range equivalence
    tests and a new tile test pass, and 39 example and gallery brains
    compared word for word against the previous build agree.
  - Measured with `cargo run --release -p ekit-core --example think_bench`
    on a Windows laptop that was not idle (Intel Core i7-9750H), sample
    role, one thread, lowest of 5 runs before and 5 after, interleaved: 627
    -> 477 ns per row at 65,536 rows, 590 -> 459 at 8,192, no change at
    1,024 and below.
  - The 32x16 role moved less than the run-to-run noise in that benchmark.
- **A thinker's workspace is 4x smaller for a typical brain.**
  - Each row of `max_batch` was padded for 64 response-curve columns
    whatever the brain had.
  - For the 5-feature, 4-action sample brain, `ekt_memory_stats` around
    `ekt_thinker_create` with `max_batch` 100,000 read 100.6 MB (1,006 bytes
    per row; 186.5 MB with 6 threads); rows are now as wide as the brain's
    own inputs and it reads 23.8 MB (238 bytes per row; 45.7 MB with 6
    threads).
  - Decisions are bit-identical.
  - One behaviour to know about: a hot-swapped brain with more curve columns
    than the brain the thinker was created with makes its first think call
    grow the row buffers (one allocation per buffer, that call only;
    `docs/integration.md` section 8 says how to keep it off the tick).
  - Before, that call allocated nothing.
- **Docs: the sync tracer page marks the Workbench commands that are not in
  this release.**
  - `docs/sync-tracer.md` described `ekit-check --first-divergence
    a.ekitsync b.ekitsync` and `ekit-view --sync`; the released Workbench
    reads replay files only.
  - The page now says so where it shows them and points at what compares two
    `.ekitsync` files today: `ekt_sync_first_divergence` (C) and
    `ekit_sync::first_divergence` (Rust), which both demos call.
- **Docs: the measurement commands work, and every number names its machine
  and date.**
  - `MEASUREMENTS.md` and the README gave `cargo run --release -p ekit-core
    --example measure`, which cargo refuses (`target 'measure' requires the
    features: 'gpu'`); the commands now carry `--features gpu`, and
    `think_bench` is named as the CPU-only benchmark that needs no GPU
    build.
  - `MEASUREMENTS.md` separates CPU numbers from GPU numbers, states the
    program, hardware and date of each, and adds the first x86_64 figures:
    `think_bench` runs on a busy Windows laptop, labelled as such.
- **Docs: the quickstart and the README use the 1.0 call.**
  - Both showed `ekt_thinker_think_cpu`, which the header marks deprecated,
    so the quickstart's own `cc -std=c99 -Wall -Wextra -Werror` command
    failed with `-Werror=deprecated-declarations`.
  - The quickstart program now includes `ekt_core.h` and calls `ekt_think`
    (compiled with those flags and run), and the README snippet does the
    same.
  - The quickstart built with `--no-default-features`, which is not what
    "CPU-only" needs (the default build is CPU-only) and drops
    `alloc-hooks`, so `console_smoke.c` failed against that library; it now
    uses the plain `cargo build -p ekit-ffi --release` the README shows, and
    says when `--no-default-features` is wanted.
  - The Windows section adds the MinGW gcc route (link `ekt.dll.lib`).
- **Lint points at `ekt_think`.**
  - The `life-only` messages named `ekt_thinker_think_life`, which the
    header marks deprecated; they now say the lines need a think call given
    a life table (`ekt_think` with `life`).
  - The designer guide's lint table gains `routine-only` and says that
    `life-only`, `squad-only` and `routine-only` are notes, not faults, and
    the quickstart and genre pages no longer say the starter brains "lint
    clean" without that exception (a brain with goals or `remember` lines
    always gets the `life-only` note).
- **Brain errors suggest the name you meant.**
  - An unknown feature, action, goal or mode name in a brain file now names
    the closest declared one: `brain line 76: unknown feature 'threat_lvl'
    (did you mean 'threat_level'?)`.
  - A name is close when it is within one edit per three characters (a
    swapped pair counts as one), or when one name is the start of the other
    (`ally_distance` for `ally_dist`); on a tie the name declared first
    wins, so the message is the same on every machine.
  - A name close to nothing keeps the message it had.
  - Load time only.
- **Docs: `ekt_core.h` no longer describes the deprecated think calls.**
  - The comments of `ekt_thinker_create`, `ekt_think`, `EktThinkArgs::life`,
    `EktThinkReport`, `ekt_replay_record` and `ekt_replay_record_life` named
    `ekt_thinker_think_cpu` / `ekt_thinker_think_life`, which the core
    header does not declare; they now describe `ekt_think`.
  - `ekt_thinker_create` also says which calls the worker threads split
    (plain ones; a call with a life table or an option runs on the calling
    thread).
  - The headers are regenerated with cbindgen 0.29.4 (the committed `ekt.h`
    had drifted from its output; no declaration changed).
  - `docs/api-1.0.md` stated 248 and 209 functions for `ekt.h` and
    `ekt_experimental.h`; they declare 251 and 212, and
    `scripts/check-core-api.py` now fails when the document's counts and the
    headers disagree.
- **Fixed: `ekt_sync_close` is behind the panic boundary** like every other
  destroy call (it dropped the log without `catch_unwind`).
  - A new test reads the C ABI's sources and fails for any `extern "C"`
    entry point that is neither behind the boundary nor on a short reviewed
    list of calls that cannot panic.
- **Fixed: a failing `ekt_think` no longer allocates.**
  - A call that returned an error formatted its message into a temporary
    string (3 allocations per failed call), so a game that sent a bad batch
    every tick (unsorted `npc_id`s, a misaligned array) paid the allocator
    every tick.
  - Error messages are now formatted straight into the thread's message
    buffer, which is allocated once by the thread's first error (256 bytes,
    growing only for a longer message) and reused.
  - The allocation test covers failing `ekt_think` and `ekt_think_range`
    calls.
- **Fixed: `EktWhy` and `ekt_explain_row` hand out the canonical NaN.**
  - A row whose scores overflowed carried the hardware's NaN bits in the why
    snapshot's logits and terms and in the explanation (`0xffc00000` on x86,
    `0x7fc00000` on Arm), so a tool that hashed or compared them across
    platforms saw a difference.
  - Every float of both is now written with the one canonical NaN
    (`0x7fc00000`), as `row_scores` and the decision score already were.
  - No other value changes.
- **Fixed: a host thread with float exceptions unmasked no longer dies
  inside a think call.**
  - The float-mode guard reset flush-to-zero, denormals-are-zero and the
    rounding mode but left the host's exception masks alone, so on a thread
    with invalid, divide-by-zero or overflow unmasked (`_controlfp_s`,
    `feenableexcept`; some engines' debug builds) the first row whose
    weighted sum overflowed took a hardware trap inside `ekt_think` (Windows
    exit code `0xC0000091`).
  - Every decision call now masks all float exceptions for its own duration
    and puts the host's control word back on return, together with the
    host's sticky exception flags: the flags the engine's maths raised are
    no longer left in the host's status register either.
  - Every other `ekt_` call that returns a status (explain, perception,
    loading ...) masks the exceptions the same way but keeps the host's
    float modes, so its results are what they were.
  - Covers x86_64 (MXCSR), 32-bit x86 (MXCSR and the x87 environment, new:
    32-bit x86 had no guard at all) and AArch64 (FPCR trap enables, FPSR).
  - Decisions are unchanged.
- **Fixed: a snapshot or replay with a plan step past the plan no longer
  panics think calls.**
  - `ekt_restore` accepted a checksum-valid snapshot whose resident had a
    plan step (or the step an interrupt saved) above 8, and the replay
    reader accepted the same words in a life record; every later think call
    on that resident then failed with `EKT_STATUS_PANIC` (an abort under the
    console profile), and so did `ekt_replay_check_file` /
    `ekt_replay_digest_file`.
  - Such words are now refused when loaded: `ekt_restore` changes nothing
    and returns an error, a replay file is refused ("resident state out of
    range"), and the replay log refuses to record them.
  - A step inside 8 but past the resident's own plan (possible after a brain
    swap) is accepted and decides normally.
  - The crashing file is a test fixture and a `replay` fuzz seed.
- **Replays record `ekt_think` with every option** (replay format 12):
  `ekt_replay_record_think(log, &args, before, modes_or_NULL,
  life_before_or_NULL)` (experimental; Rust `ReplayLog::record_think` with a
  `ThinkCall`) stores the call from the same args after it ran, in a new
  `RECT` record: the rows as given (floats, or the Q16.16 / Q48.16
  integers), the NPC rows, candidate runs and list, outcomes, the chosen
  candidates, the checks flag, and each row's mode and the life call
  (resident states before and after, pulse, node budget) when it had them.
  - `ekt_replay_check_file` re-decides it through `ekt_think` and checks
    decisions, report, modes, resident states and the chosen candidates (new
    `EKT_REPLAY_MISMATCH_CANDIDATE`).
  - A recorded game that uses candidates, outcome feedback or fixed-point
    rows now re-decides and can be checked.
  - A call without those options keeps the older record and file format;
    formats 1 to 11 read unchanged.
  - Recording allocates nothing (tested).
  - A why snapshot changes no decision and is not stored.
  - `args->adapter` must be the replay's adapter, and the inputs exactly
    `batch_rows * row_stride` values (a reader refuses any other `in_len`);
    a batch split with `ekt_think_range` is recorded once with the ranges'
    summed report (docs/integration.md).
  - The checks flag is stored only in `RECT` records.
  - Spec `spec/replay-v12.md`; conformance suite 2.5.0 adds format-12
    vectors.
- **Determinism checks in `ekt_think`** (on by default; the new
  `EktThinkArgs::flags`, formerly `reserved[0]`, with `EKT_THINK_UNCHECKED`
  turns them off; the remaining words are now `reserved2[7]`): rows whose
  `npc_id`s are not strictly increasing are refused
  (`EKT_STATUS_NPC_ORDER`), and so is a tick that does not advance on the
  thinker (`EKT_STATUS_TICK_NOT_ADVANCING`; the tick is `pulse` with a life
  table, else `state_version`).
  - Nothing is decided on a refusal.
  - `ekt_think_range` checks the order of its own rows and the boundary with
    the row before `first_row` (O(batch) over a split batch), and accepts
    the thinker's current tick as well as a newer one so the ranges of one
    batch can share a thinker; only a later `ekt_think` (or a range call
    with a newer tick) advances it, so a batch repeated through range calls
    is not detected: games that decide a tick in one call should use
    `ekt_think`.
  - A caller whose `struct_size` ends before `flags` (an older header) reads
    it as 0, so the checks are on for every accepted size.
  - The deprecated think calls never check.
  - **Breaking for `ekt_think` callers that repeat a tick or send unsorted
    rows** (unreleased call).
  - The `ekt_think` path reads no clock (`measured_cpu_ns` is 0); the
    deprecated calls stay self-timed.
  - The budgeted crowd stays experimental.
- **Rollback snapshots** (1.0 core, now 39 of 40): `ekt_snapshot` (with
  `buf` NULL it reports the size) and `ekt_restore` copy the thinker's last
  tick, the life table and the perception memory table into a caller-owned,
  versioned, checksummed buffer (`spec/snapshot-v1.md`), allocation-free; a
  restore checks the whole buffer before it changes anything
  (`EKT_STATUS_BAD_SNAPSHOT`).
  - Snapshot at tick 500, run 100, restore, run again: identical hashes
    (tested).
  - Restore plus 8 frames of 32 NPCs with a life table: about 0.1 ms in a
    release build.
- **Brain hash and source maps** (binary brain format 19; formats 9 to 18
  still load): `ekt_brain_hash` is SHA-256 (in-tree, FIPS 180-4 vectors) of
  the brain's canonical binary form (EKIT-BRAINHASH v1): comments, layout
  and the order of an action's `feature` lines do not change it, anything
  that can change a decision does.
  - Compiled brains carry a source map: file, line and column of every
    action, term, target, consider, curve, `min_commit`, `cooldown` and
    `style` block line under a rule id (`kind << 28 | a << 14 | b`; style
    lines `EKT_RULE_STYLE`).
  - Rule ids are positional, valid only with the brain hash of the brain
    that made them (`Brain::rule_for_hash` checks both).
  - A feature term of a row in a non-default style points at that style's
    line when it set the weight.
  - The hash always covers format-19 bytes, whatever the current format.
  - `EktWhy` fills its spans and the new `rule_id` words (former reserved
    words; sizes unchanged; the shrunk `EktWhyVeto::reserved` is now
    `reserved2[2]`); `ekt_brain_rule_span` and `EKT_NAME_SOURCE_FILE`
    resolve them (experimental).
  - Spec: brain-v1 r4 section 18.
- **Attribution hashes** (experimental): `ekt_npc_hashes` (a decision hash
  per NPC) and `ekt_thinker_row_inputs` (a row's input columns and their
  hash) narrow a desync to the NPC, then to the input column or, when the
  inputs agree, to the brain rule (`EktWhy` rule ids). aihash-v1 r2.
- Conformance suite 2.4.0: vectors re-recorded at brain format 19 with a
  `brain_hash` per `brain_binary` vector; no expected decision changed.
  - New C example `rollback.c` (snapshot, restore, rule spans; run in CI).
- Fixed: `certify`'s SHA-256 self-test expected a mistyped digest of "abc"
  (it now uses the core SHA-256).

- **One think call: `ekt_think(thinker, &args)`.** `EktThinkArgs` holds
  every input and output of a decision call and starts with `struct_size`
  (so it can grow) and ends in reserved words. It covers what
  `ekt_thinker_think_cpu` and `ekt_thinker_think_life` do (the life table
  is an optional pointer) and four new options, each off when left 0/NULL
  (the decisions are then bit-identical to the old calls; goldens
  unchanged, `DECISION_MATH_VERSION` stays 3):
  - **candidate scoring**: per NPC a run of game-supplied `EktCandidate`s
    (up to 1,024, optionally for one verb) scored by the brain's `target`
    lines and curves like target slots; `out_candidate` returns the
    winning index. No brain-language change and no format bump: candidates
    reuse `target_features` and `target` lines;
  - **action outcome feedback**: `outcomes` (`EKT_OUTCOME_RUNNING`,
    `_SUCCEEDED`, `_FAILED`); succeeded or failed ends the current verb
    (no `min_commit` hold, no switch cost or keep bonus, `cooldown`
    starts), and a failed verb is not retried the same pulse unless it is
    the only legal one;
  - **fixed-point rows**: Q16.16 `int32` and raw Q48.16 `int64` inputs,
    converted exactly (round to nearest even, then `* 2^-16`);
  - **why snapshot**: a fixed-size, versioned `EktWhy` per row (top 4
    verbs, logit parts, largest terms, vetoes and their kind, mode, style,
    reason; each verb, term and veto carries its brain line's `rule_id`
    and span).
  `ekt_think_range(thinker, &args, first_row, row_count)` decides one range
  so a job system can split a batch: any split, in any order, writes the
  same bits, and workers may run at once on disjoint ranges of the same
  output arrays. Both are allocation-free with every option on. Rust:
  `CpuThinker::think(&brain, ThinkArgs, ThinkOut)` and `think_range`
  (whose `ThinkOut` covers the range alone, so threads can each hold a
  `split_at_mut` piece).
  - Versioning: a smaller `struct_size` (an older header) is accepted at
    any field boundary from `out_traces` on, the missing fields reading as
    0; `why_size` may be any published `EktWhy` size. `EKT_THINK_ARGS_INIT`
    initialises the struct in C99 and C++11.
  - `EktThinkReport` gains `used_threads` (the thinker's worker threads
    decided the call; only option-free calls are split) and
    `think_options` (`EKT_THINK_OPTION_*`) from its reserved words; the
    tail is renamed `reserved_tail2`. Layout unchanged.
  - `ekt_replay_record` and `ekt_replay_record_life` have no room for the
    options and refuse (`EKT_STATUS_INVALID_ARGUMENT`) a call whose report
    has `think_options` set; `ekt_replay_record_think` records it (replay
    format 12, below).
  - Candidate ties go to the first candidate in run order: sort runs by a
    stable id.
- `ekt_think` and `ekt_think_range` take the core slot reserved for them (37
  of 40 functions).
  - `ekt_thinker_think_cpu` and `ekt_thinker_think_life` leave the core list
    for `ekt_experimental.h`; with `ekt_thinker_think_budget` and
    `ekt_thinker_think_compact` they are **deprecated** (still declared,
    unchanged signatures, the same path), marked `EKT_DEPRECATED("...")` in
    the headers (GCC/Clang attribute, MSVC `__declspec`, C++14
    `[[deprecated]]`; off with `EKT_NO_DEPRECATION_WARNINGS`).
- New C example `think_args.c` (built and run in CI); `core_smoke.c` uses
  `ekt_think`.
  - Conformance suite 2.3.0 adds 6 `ekt_think` vectors (candidates,
    outcomes, Q16.16, Q48.16, all together); its runner needs `ekt_think`.
  - Spec: decision-math-v3 r3 section 14a, brain-v1 r3.

- **1.0 core header.**
  - `ekt_core.h` is now the 1.0 core: the 37 functions covered by the ABI
    freeze (list and reasons in `docs/api-1.0.md`, names in
    `docs/api-1.0-core.txt`, capped at 40 by `scripts/check-core-api.py` in
    CI).
  - New `ekt_experimental.h` holds every other declaration and is marked as
    not covered by the ABI freeze.
  - `ekt.h` still declares everything, so existing code compiles unchanged;
    the three headers mix in any order.
  - The core gained the life think call and table, the hashes,
    `ekt_explain_row`, `ekt_brain_check_file`, `ekt_replay_record_life`,
    `ekt_replay_digest_file` and the sync tracer's recording calls; the
    budgeted crowd calls moved to the experimental header (`ekt_core.h` was
    never released).
  - No signature, layout or decision changes.
- **`ekit-ffi` builds CPU-only by default.**
  - The `gpu` and `remote` features are opt-in: `cargo build -p ekit-ffi` is
    now the CPU-only library (with `alloc-hooks`).
  - Build the full library with `--features gpu,remote`.
  - The released archives are unchanged: the release workflows pass the
    features explicitly.
  - A build that relied on the old default to get the GPU engine now gets
    `EKT_STATUS_UNSUPPORTED` from the GPU and `ekt_remote_*` calls.

- Renamed reserved fields that shrank; layout unchanged.
  - `EktBudgetReport.reserved_tail` -> `reserved_tail2` (`[7]`),
    `EktNpcCandidates.reserved` -> `reserved2` (`[1]`),
    `EktReplayReport.reserved_tail` -> `reserved_tail2` (`[4]`),
    `EktTraceEntry.reserved_tail` -> `reserved_tail2` (`[1]`), and the same
    fields of the `ekit-core` mirrors.
  - Sizes and offsets are unchanged; C code that wrote these words by name
    needs the new name.
  - `check-abi.py` against v0.1.0 passes again.
  - The conformance vectors keep their `"reserved"` key.

- Conformance suite 2.2.0: vectors re-recorded for brain format 18 / replay
  format 11; decisions unchanged.
  - Binary brains and the brain inside each replay vector are format 18
    bytes; `brain_reject/min-format-too-new` uses `min_format = 19` and
    `binary-format-16` is now `binary-format-19`.
- The handles `ekt_slots_live` returns are documented as borrowed (owned by
  the slots, never destroyed).
  - A debug build of the library refuses `ekt_brain_destroy` /
    `ekt_adapter_destroy` on them and sets the last error, where it used to
    free memory it does not own.
- `ekt_last_error_message`, the name getters and the text exports truncate
  at a character boundary, so a short buffer no longer ends in half a UTF-8
  character.
- Every array the C ABI reads or writes is checked for alignment: a
  misaligned pointer returns `EKT_STATUS_INVALID_ARGUMENT` ("<arg> is
  misaligned") instead of undefined behaviour.
  - The header's conventions say so.
- New status `EKT_STATUS_UNSUPPORTED` (16): a CPU-only library (built
  without the `gpu` or `remote` feature) now answers its compiled-out entry
  points with it, instead of `EKT_STATUS_NO_ADAPTER` /
  `EKT_STATUS_HOST_SPAWN_FAILED`, which suggested a missing device or file.
  - A game that tested for those two on the CPU-only library tests for 16 as
    well.
- `ekt.h` and `ekt_core.h` can be included together in either order: in
  `ekt.h` the core types are wrapped in `#if !defined(EKT_CORE_H)`.
  - Before, `ekt.h` after `ekt_core.h` redefined every core type.
  - Checked in CI as C99, C11 and C++11 (`examples/c/mixed_headers.c`).
- `ekt-host` no longer follows `$EKT_HOST_PATH` in release builds (only in
  debug builds or with the `host-path-env` feature), and obeys
  `$EKT_HOST_FAULT` only when built with the `test-fault` feature.
- `ThinkReport` no longer implements `PartialEq`/`Eq`: it carries
  `measured_cpu_ns`, so two reports of the same decisions were never equal.
  - Compare the fields you mean (replays already compare the counts and the
    `state_version`).
- `include` is confined to the folder of the brain being loaded and the
  folders below it: an absolute path, or one that leads above that folder
  (`..`, or a link pointing outside), is refused with a line error instead
  of reading any file on the machine.
  - `examples/roles/sniper.brain` moved to `examples/sniper.brain` (next to
    the base it includes).
- Perception memory joins the lockstep checksum: `MemoryTable::state_hash` /
  `ekt_memory_hash` is EKIT-AIHASH v1 over every memory row, the same family
  as `ekt_decisions_hash` and `ekt_life_hash` (chain them by passing the
  previous hash as the seed).
  - Word order and a test vector are in `docs/lockstep.md`.
  - The FNV `MemoryTable::digest` stays for existing callers.
- `CoreError` is `#[non_exhaustive]` (match with a `_` arm), and its GPU
  variants (`NoAdapter`, `DeviceRequest`, `Device`, `Map`, `StaleTicket`,
  `Busy`, `NotReady`) exist only with the `gpu` feature.
  - File failures are a new `CoreError::File { what, path, kind, reason }`
    that keeps the path and the `std::io::ErrorKind` (brain and adapter
    `load_path`, replay and training-log reads and writes) instead of
    "failed to read brain file from path"; the C ABI still returns
    `EKT_STATUS_INVALID_ARGUMENT` for them, and `ekt_last_error_message` now
    names the file.
- Crowds are repeatable by default: a new crowd cursor (`CrowdCursor::new`,
  `ekt_crowd_create`, `ekt_crowd_create_prioritized`) decides a fixed
  `min(256, population)` NPCs per frame whatever the time.
  - The wall-clock budget is an explicit opt-in
    (`CrowdCursor::with_wall_clock_budget` / `set_wall_clock_budget`; in C
    `ekt_crowd_set_fixed_rows(crowd, 0)`, whose meaning is unchanged), and
    its frames report `wall_clock = 1` in `BudgetReport` / `EktBudgetReport`
    (the first reserved word; size and every other offset unchanged).
  - A game that relied on the old budgeted default adds that one call.
- Replay files with a malformed perception memory row (a ring length or
  cursor past its capacity) are refused by `ReplayFile::from_bytes` instead
  of panicking the re-run.
  - `PerceptionRecord::rerun` now builds one memory row per input
    (`inputs[i]` in row `i`) rather than `max(row) + 1` rows, so a crafted
    row id can no longer overflow or allocate gigabytes.
- Sync tracer: find any lockstep desync, not just AI ones.
  - New crate `crates/ekit-sync` (`no_std` + `alloc`, no dependencies,
    nothing about brains) and `ekt_sync_*` in the C ABI (new functions and
    structs `EktSyncStats`, `EktSyncDivergence`; ABI unchanged at 1): the
    game records any per-tick state (positions, RNG, entity counts, physics)
    on named channels; every tick gets an EKIT-SYNCHASH v1 hash (FNV-1a 64,
    specified in `docs/sync-tracer.md`) and every channel one; full-bytes or
    hash-only mode, optional canonical NaN, a ring of the last N ticks for
    always-on capture, and no allocation per tick after `ekt_sync_open`.
  - Logs are written as a new `.ekitsync` container (own magic `EKITSYNC`,
    version 1; replay formats untouched), and `ekt_sync_first_divergence`
    names the first tick, channel, record, entity and byte that differ, with
    both values.
  - `ekt_sync_record_decisions` puts Ekit decisions (per row, or their
    `ekt_decisions_hash`) on a channel of the same timeline.
  - Demos: Rust `cargo run -p ekit-sync --example two_machines` (hash map
    order) and C `examples/c/sync_two_machines.c` (entity table order, AI
    included); new fuzz target `sync_file`.
- `docs/npc-types.md`: which features for which NPC.
  - A matrix of thirteen NPC types (guard, soldier, squad leader, companion,
    villager, shopkeeper, crowd, boss, wildlife, RTS unit, faction AI, AI
    director, rival) against the engine's features, then per type what the
    game senses and sends, what it does with the decision, which brain lines
    to use and why, `.checks` rules that prove the behaviour (each linted
    against a brain), and the file to start from.
  - Features not merged yet are marked "coming".
  - Linked from the README and the quickstart.
  - Docs only.
- Census generator (`docs/census.md`): a `.census` spec (`population 500
  seed 42`, `param bravery normal mean 0.5 sd 0.15 clamp 0 1`, `uniform`,
  `beta`, `choice`, `const`, `round`, `correlate a b -0.6`, `style coward
  10% when bravery < 0.25`, `archetype veteran 5%` blocks, ids and names)
  generates a seeded NPC population whose per-NPC `times` parameters, styles
  and archetypes are the same bits on every platform: splitmix64 streams per
  NPC, polar Box-Muller, a Gaussian copula through an f64 Cholesky factor,
  and libm-free `ekit_core::dmath::exp64` / `ln64` (new; not on the decision
  path, decision math unchanged).
  - Golden digests pin the generated populations.
  - CSV and JSON output, a text report (quantiles, histograms, realized
    correlations and exact mixes against the spec) and a check against the
    brain (`unread-param`, `unset-param`, `unknown-style`, `unused-style`).
  - CLI: `cargo run -p ekit-core --example census -- spec.census --out
    pop.csv`.
  - Examples: `examples/census/villagers.census` and `soldiers.census` with
    their brains.
  - C ABI (new functions and structs, ABI unchanged): `ekt_census_generate`
    writes into caller buffers, `ekt_census_name`, `ekt_census_check`,
    `EktCensusBuffers`, `EktCensusInfo`, `EKT_CENSUS_*`.
  - No brain or replay format change.
- Samples (`docs/samples.md`).
  - A stealth guard (`examples/samples/stealth/`): alert levels as modes
    (unaware, suspicious, searching, alert, returning), every feature but
    three from the perception helpers, a scripted level (walls as the game's
    raycast, a lit courtyard, a bottle, a locker) that plays 90 s and
    records a format-7 replay, and a `.checks` file (alarm after a clear
    sighting, no unaware/suspicious flicker, searchers reach the last-known
    spot, alert decays to searching).
  - A companion (`examples/samples/companion/`): goals with fixed plans,
    `remember`ed events and perception familiarity, a scripted journey with
    two ambushes, a fall, a sprint and a stranger, a replay and a `.checks`
    file (stays close, heals in time, leaves the kills to the player).
  - `cargo run -p ekit-core --example stealth_sample` / `companion_sample`;
    the tests judge every rule,
    pin each session's digest and re-read the committed replays.
- Personalities showcase (`gallery/personalities/`): one soldier brain
  played as a coward, a hothead, a veteran, a loyal bodyguard, a glory hound
  and a cautious medic, through five per-NPC parameters and four styles
  only.
  - A test fights the same seeded battle with each,
    asserts the documented differences and bit-identical re-runs, and writes
    the README's table of what it measured.
- AI director sample (`examples/samples/director/`,
  `docs/samples-director.md`): Left 4 Dead-style pacing from one brain row
  decided once per pulse over level-wide aggregates (intensity, damage
  taken, enemies near, low ammo, downs, time since the last peak, progress).
  - Verbs `build_up`, `spawn_wave`, `spawn_special`, `peak`, `relax`,
    `reward`, `hold`; modes `build_up -> peak -> relax -> build_up` with
    `min_stay` and transitions on intensity thresholds plus time fallbacks,
    so the rhythm is guaranteed.
  - The `director` example plays a seeded 10-minute level (2 pulses/s, a
    4-survivor squad) and writes a replay; a test checks the
    rhythm on 65 levels, reruns and 1 vs 2 threads bit for bit, the replay,
    and a golden digest; `director.checks` states the rhythm as Workbench
    time rules.
  - Uses only existing features: no engine, brain-format or replay-format
    change.
- Genre guides (`docs/genres/`): an index and one guide each for stealth
  guards, squad shooters, lockstep RTS, colony and life sims, companions,
  rollback fighting games and open-world crowds.
  - Each names the features that matter and why, carries a starter brain,
    the per-tick integration loop, `.checks` rules (checked with `ekit-check
    --lint` against the starter brain), how to record and replay a bug, and
    pitfalls; numbers only from `MEASUREMENTS.md` and the tests.
  - Starter brains and adapters in `examples/genres/`; a test
    loads and lints each one, decides a seeded run on one and two threads,
    fails on a verb that never wins, and checks that every guide carries its
    brains verbatim.
  - Brains for squad tokens, schedules and needs and the planner are in
    `examples/genres/pending/`.
  - `docs/when-not-to-use.md` now mentions the perception helpers and modes
    in its stealth paragraph.
- Console hooks (docs/consoles.md).
  - `ekt_set_allocator` routes every heap allocation of the library (the C
    ABI, ekit-core and `std`, through a `#[global_allocator]` in the C
    library) to the game's malloc / realloc / free callbacks with alignment
    and a user pointer; it must come first and returns the new
    `EKT_STATUS_ALLOCATOR_LOCKED` (15) once the library has allocated.
  - `ekt_memory_stats` reports bytes live and peak, allocation and free
    counts.
  - `ekt_set_log_callback` / `ekt_set_log_level`: the library never prints;
    caught panics (which `std`'s hook used to print to stderr), failing
    calls' messages and, in GPU builds, wgpu's `log` output go to the game's
    sink.
  - `ekt_set_clock`: the game's clock for `measured_cpu_ns` and time budgets
    (`ekit_core::clock::set_clock_source`).
  - Buffer twins of the path calls: `ekt_replay_write_memory`,
    `ekt_replay_check_memory`, `ekt_train_write_memory`, `ekt_train_memory`.
  - Feature `console` on `ekit-ffi` (CPU-only, refuses `gpu`/`remote`, no OS
    clock via the new `ekit-core` feature `external-clock`) and profile
    `console` (release with `panic = "abort"`).
  - New tests: zero allocations per decision call through the C ABI after
    warm-up (`alloc_hooks`), every entry point catches panics, caught panics
    print nothing, memory images equal the files; C example
    `console_smoke.c` (custom allocator, log sink, clock) runs in CI on
    Linux (also against the console library), macOS and Windows.
  - C ABI stays 1 (new functions and a new status code only).
- Release packaging: `release.yml` drafts the release (the release manager
  publishes)
  with `ekit-<version>-<target>` archives for Linux x86_64/aarch64 (built on
  Ubuntu 22.04), Windows x86_64, macOS universal (x86_64 + arm64), Android,
  iOS and WebAssembly, `SHA256SUMS`, a CycloneDX SBOM, build-provenance
  attestations, and optional Authenticode (Azure Artifact Signing) and Apple
  codesign/notarization when their secrets are set.
  - Versioning rules (release semver vs C ABI vs brain/replay/decision-math
    formats) and the checklist: `docs/releasing.md`.
  - Pull requests now run `scripts/check-version.sh`, a C ABI compatibility
    check against the base branch (`scripts/check-abi.py`) and `cargo deny`
    (`deny.toml`); a dry run packages Linux x86_64 when the release inputs
    change.

- Replays of life (replay format 8): `ekt_replay_record_life` records an
  `ekt_thinker_think_life` call with its pulse, each row's resident and
  every resident's whole state before and after the call
  (`ekt_life_save_rows`, `EKT_LIFE_ROW_WORDS` = 34 opaque words; core
  `LifeTable::row_words` / `set_row_words`), plus the rows' modes when
  given; `ekt_life_push_event_recorded` and `ekt_life_clear_recorded` record
  the events between calls.
  - `ekt_replay_check_file` / `ReplayFile::replay` re-decide each life call
    from its recorded state and compare decisions, modes and every
    resident's state after the call bit for bit, and run life forward
    through the recorded events to count calls that start from a state the
    record before does not explain (an unrecorded event, or calls missing in
    between).
  - `EktReplayReport` gains `first_mismatch_kind` (`EKT_REPLAY_MISMATCH_*`),
    `life_records`, `unrecorded_life_records` and
    `first_unrecorded_life_record` from its reserved tail (size unchanged).
  - Every record re-decides without the ones before it, so
    `ekt_replay_write_last` (the last N calls of a log) and
    `ekt_replay_trim_file` (core `trim_replay`, `ReplayLog::to_bytes_last`)
    trim any file at any call: the plugins' crash dumps no longer parse the
    record layout.
  - Core: `ReplayRecord::life` (`LifeCall`) and `::life_ops` (`LifeOp`),
    `resident_info`.
  - Logs without life are still written as format 7 or 6; formats 1 to 7
    load and re-decide unchanged (every golden digest unchanged).
  - The replay digest (`replay_file_with_digest`, `ekt_replay_digest_file`,
    the desync-check kit) takes each life call's residents after the call
    through the lockstep life hash (`ekt_life_hash`, seed 0), so a diverged
    goal, plan step or memory changes it; files without life digest as
    before.
  - New golden `tests/golden/battle-life.ekreplay` (listed in
    `tests/golden/digests.txt`).
  - C ABI stays 1 (functions and constants added, reserved words given
    meaning); brain format and decision math unchanged.
- Squad coordination (brain format 16, replay format 9): attack tokens
  (`token attack_player max 2 [per_target]`, `needs_token`,
  `token_priority`), squad roles (`role leader max 1 prefer leadership`,
  `role_bias`, `only_role`, `role_switch_cost`) and target hysteresis
  (`target_switch_cost`, `target_keep_bonus`, `target_min_commit`).
  - Read by the new `ekt_thinker_think_squad` / `CpuThinker::think_squad`,
    which takes one `EktSquadRow` per NPC (squad id in; role, token, target
    and their ages in/out; `ekt_squad_row_default`).
  - Tokens go to last pulse's holders first, then by score, priority feature
    and `npc_id`; a row refused a token takes its next-best legal verb.
  - No result depends on row order.
  - Squad calls are recorded with `ekt_replay_record_squad` and re-decide
    bit for bit; new golden replay `tests/golden/battle-squad.ekreplay`.
  - Name kinds `EKT_NAME_TOKEN` (8) and `EKT_NAME_ROLE` (9); seven lint
    codes (`squad-only`, `unused-token`, `token-on-supervisor`,
    `no-default-role`, `unreachable-role`, `unused-role`,
    `role-limited-supervisor`).
  - Additive: older brains and replays load and decide exactly as before,
    and every other think call ignores the new lines, so the decision math
    is unchanged (3).
  - Example: `examples/squad_tokens.brain`.
- Schedules, needs and a command hierarchy (brain format 17, replay format
  10).
  - **Schedules:** `schedule <clock feature> [period <p>] [offset
    <feature>]` and `block <from>..<to> <name> [legal ...; bias <verb> <n>;
    for <styles>]` lines: the clock plus a per-NPC offset, wrapped into the
    period, picks the first block that holds it (half-open, `22..6` wraps
    across midnight), which narrows the legal verbs and adds biases; `for`
    keeps a block to some styles.
  - Pure features: every think call applies it.
  - **Needs:** `need <name> decay <d> satisfied_by <verb> <amount> ...` in
    the header; actions read a need with `need <name> <w> [curve ...]` or
    `feature need.<name> <w> [curve ...]` (`w * curve(value)` added to the
    score).
  - Values are urgencies in `[0, 1]` the game keeps in the new
    `EktRoutineRow.needs` (80-byte per-NPC block, in/out) and each decided
    pulse steps `min(1, max(0, (v + decay) - satisfied))`.
  - **Orders:** `issue <order> [priority p] [expires n]` in an action posts
    the order to the group the NPC leads (`EktRoutineRow.lead_group_id`) on
    an `EktOrderBoard`; members (`group_id`) read it with `when order =
    <name|none> legal ...; bias ...`, and `ignore_orders when <cond> cost
    <c>` lets a member under fire break the order's legal list at a cost.
  - Orders take effect from the next pulse (one pulse per rank; no
    dependence on row order, batch splits or threads) and resolve by
    priority, then issuer `npc_id`; an issuer may replace its own order.
  - Orders match across brains by name (`ekt_order_code`, FNV-1a).
  - New C calls: `ekt_thinker_think_routine`, `ekt_routine_row_default`,
    `ekt_order_board_create` / `_destroy` / `_slots` / `_set` / `_clear`,
    `ekt_order_code`, `ekt_replay_record_routine` (replay format 10: pulse,
    board, routine rows before and after; logs without routine records are
    still written as 9 or lower), `ekt_lint_orders`; `EKT_NAME_NEED` (10),
    `EKT_NAME_BLOCK` (11), `EKT_MAX_NEEDS`, `EKT_NO_ORDER`.
  - New lints `routine-only`, `schedule-overlap`, `schedule-gap`,
    `need-unsatisfied`, `need-unread`, and across brains `order-unread`,
    `order-never-issued`.
  - `examples/villager_schedule.brain` and `examples/squad_orders.brain`
    (with adapters), designer guide section 11, golden replays
    `tests/golden/village-routine.ekreplay` and
    `tests/golden/company-orders.ekreplay`.
  - Older brains and replays load and decide exactly as before (every
    existing golden digest unchanged); C ABI stays 1 (functions and types
    only added); decision math unchanged (3).
  - Not yet: routine terms in `ekt_explain_row`, routine calls through
    `ekit-remote`, and needs or orders on the life, compact, threaded or GPU
    calls (they read every need as 0 and no order; schedules work there).
- Bounded, deterministic planner (brain format 18, replay format 11;
  GOAP-like, for companions and immersive-sim NPCs).
  - `facts = a, b, ...` (up to 64) names world facts the game reports per
    resident as one 64-bit word (`ekt_life_set_facts`,
    `LifeTable::set_facts`); actions get `pre` and `eff` lines (`!x` =
    false) and a cost (`cost <n>`, default 1, plus `cost_feature <feature>
    <weight> [curve ...] [times ...]` per row); a goal with `want <facts>`
    and `plan auto` has its plan found at runtime: A* over fact words, at
    most `plan_len` steps (1..8) and `plan_nodes` expansions (1..1024,
    default 256), admissible heuristic, a total tie-break order (f, then
    higher g, then action id, then fact word, then depth), a fixed-function
    node index (no seeds, no clocks), `f32` costs summed in step order: the
    cheapest plan within the bounds, bit-identical everywhere.
  - The plan fills the resident's plan slots and its next step gets
    `plan_bonus` like a fixed plan; a step is done when its effects show in
    the facts; the plan is made again when the next step's `pre` fails or a
    fact a remaining step or a want reads is not what the plan expected.
  - The goal completes when its wants hold.
  - Per-call node budget across rows (`ekt_thinker_set_planner_budget`,
    `CpuThinker::set_plan_budget`): a row that cannot pay a full search
    keeps its previous plan and plans later; `ekt_thinker_planner_report`
    (`EktPlannerReport`).
  - `ekt_life_plan_info` (`EktLifePlanInfo`: facts, plan facts, status, why,
    cost, nodes, pulse) and `ekt_life_explain_plan` (text); `EKT_NAME_FACT`
    (12), `EKT_MAX_FACTS`, `EKT_MAX_PLAN_NODES`, `EKT_PLANNER_*`.
  - `ekt_life_copy` copies the plan state; `ekt_life_hash` adds three words
    for a resident with planner state (tables without it hash as before).
  - New lints `unreachable-want`, `impossible-pre`, `fact-never-set`.
  - `examples/companion_planner.brain` (fetch the medkit, open the door,
    heal the player, regroup); tested optimal against brute
    force on 400 random problems, the same under row shuffles, node budget
    and cap, replanning, rollback, and a 300-pulse golden digest.
  - Life replays (replay format 11): each resident's recorded state carries
    the facts and plan state (`EKT_LIFE_ROW_WORDS` / `LIFE_ROW_WORDS` 34 ->
    45; format 8 to 10 life records still load, the planner words read as
    0), each life record carries the planner node budget the call ran with
    (`ekt_replay_set_planner_budget`, `ReplayLog::set_plan_budget`), and
    `ekt_life_set_facts_recorded` / `LifeTable::set_facts_recorded` records
    a facts change between calls (`LifeOp::SetFacts`); a log with life
    records is written as format 11.
  - `tests/golden/battle-life.ekreplay` is re-recorded as format 11 and the
    format-8 file is kept as `battle-life-format8.ekreplay` (same digest).
  - C ABI stays 1 (functions and structs only added); decision math
    unchanged (3); older brains and replays decide exactly as before (every
    golden digest unchanged).
- Specifications and a conformance suite: `spec/` writes down the brain
  language (`brain-v1`, feature level 15: considerations scoring, modes,
  declared ranges), the decision math to the bit (`decision-math-v3`,
  including the engine's `exp`, the mode step and the canonical NaN), the
  replay and binary brain formats (`replay-v7`: replay formats 1 to 7 with
  mode and perception records, binary brain formats 9 to 15), the perception
  and memory helpers (`perception-v1`) and the lockstep hash (`aihash-v1`);
  each document carries a revision table.
  - `conformance/` (suite 2.1.0) holds 211 language-neutral vectors (JSON
    plus replay files) generated by the reference engine: every keyword,
    curve kind and supervisor path, modes and their transitions,
    considerations scoring, NaN rows, no legal verb, ties, overflow, the
    life path with its hash, the decisions hash, the perception helpers,
    rejected brains and adapters, replay formats 1 to 7 and malformed files.
  - CI checks the committed vectors are current, that the spec's replay
    encoder writes what `ReplayLog` writes, and runs them through the
    engine's own C ABI (`EKT_WRITE_CONFORMANCE=1` regenerates them).
  - `certify` (an `ekit-ffi` example) runs the suite and desync checks
    (threads, row-by-row batches, host flush-to-zero modes, repeat runs,
    replay round trips) against any library exporting the C ABI (`--lib`,
    opened at run time) and writes a JSON report with its SHA-256, ready for
    the vendor's Ed25519 signature.
- Decisions no longer depend on the host thread's CPU float modes: every
  decision call and worker thread runs with IEEE defaults (no flush-to-zero,
  no denormals-are-zero, round-to-nearest) and restores the host's modes on
  return (x86_64 MXCSR, AArch64 FPCR).
  - Game hosts that set FTZ/DAZ for speed used to get different bits
    wherever a value was subnormal.
- Docs split: a short README, a 10-minute quickstart, a designer guide, an
  integration guide, the determinism contract and a "when not to use" page
  under `docs/`.
  - Release archives include `docs/`.
- Brain gallery (`gallery/`): ten ready-to-use role brains with adapters and
  READMEs (RTS worker, squad soldier, archer, cavalry, town guard, villager
  routine, faction ruler, companion, wildlife, boss phases), an index, and a
  contribution guide.
  - A test lints every one, checks supervisor safety and thread
    determinism, and fails on any verb that never wins over a seeded sweep.
  - MIT OR Apache-2.0, like the engine.
- `scoring = considerations`: bounded, multiplicative ("infinite axis")
  scoring.
  - Each action scores `weight * product of its considerations`, each a
    curve output clamped to 0..1 with Dave Mark's compensation for their
    number; the best score wins, or with `temperature > 0` a softmax of
    `score / temperature` drives `variety`.
  - Opt-in; utility brains decide bit for bit as before.
  - Brain format 14 (older brains still load); decision math unchanged (3).
  - New golden replay `tests/golden/battle-considerations.ekreplay`.
- More targets for the determinism promise, with a tier table in
  `docs/determinism.md` ("Platform tiers").
  - Tier 1 (golden battles re-decided in CI to the x86_64 digests): Linux
    ARM64 (`ubuntu-24.04-arm`) and WebAssembly (`wasm32-wasip1` under
    wasmtime, plus a wasi-sdk C program through the C ABI), next to Linux
    x86_64, macOS ARM and Windows.
  - Tier 2 (CPU-only library built in CI): `wasm32-unknown-unknown`,
    `aarch64-linux-android` and `aarch64-apple-ios` (non-blocking job).
  - Releases add Linux ARM64 and CPU-only Android, iOS and WebAssembly
    archives.
- NaN bits: a row whose weighted sum overflows now hands out one canonical
  NaN (`0x7fc00000`) in `row_scores` on every platform (x86 made
  `0xffc00000`, ARM `0x7fc00000`); decisions never depended on NaN bits and
  no golden digest changed.
  - `ekit_core::dmath::canonical_nan`.
- `wasm32-unknown-unknown` has no clock: `measured_cpu_ns` is 0 there and a
  time budget is not enforced (before, `Instant::now` panicked).
- C example `replay_check.c`: re-decide replay files through the C ABI.
- Desync-check kit: `crates/ekit-ffi/examples/c/desync_check.c` (C99, only
  libekt) and the `desync_check` example (Rust) re-decide the golden battles
  on any target, again with flush-to-zero where the CPU allows, run an FTZ
  probe, and print a PASS/FAIL report with the platform and an `EKIT-DESYNC
  v1` summary line (`docs/desync-check.md`).
  - CI runs both on Linux, Windows and macOS.
  - The golden digests moved to `tests/golden/digests.txt`, read by the test
    and the kit.
- `ekt_replay_digest_file` (new function, ABI unchanged):
  `ekt_replay_check_file` plus the FNV-1a digest of every re-decided
  decision (`ekit_core::decisions_digest`, `replay_file_with_digest`).
- Semantic lint: `range <feature> <lo> <hi>` / `target_range` header lines
  declare what the game sends (no decision changes; text form only), and
  `ekt_brain_lint` gains `never-legal`, `never-wins`, `curve-range`,
  `saturating-weights`, `idle-style`, `twin-actions` and `idle-variety`.
  - Every message about a line names it (`line 12: ...`).
  - No ABI change.
- Modes (brain format 15): `modes = unaware, suspicious, alert` names an
  NPC's states (the first is the initial one); `transition <from|*> -> <to>
  when <feature> <op> <n> [and ...] [after <n> pulses]` (or `when
  interrupt`) moves between them, tried in file order once per pulse before
  scoring, first match wins; `mode <name>` blocks narrow the legal verbs
  (`legal`), pick a style (`style`), add `bias <verb> <n>` and hold the NPC
  (`min_stay`, which interrupt transitions ignore).
  - Works under both scoring modes.
  - The game keeps the mode in two once-reserved candidates words
    (`mode_id`, `mode_age_pulses`; zeros = a fresh NPC, and a brain without
    modes needs zeros) and reads the new one with `ekt_thinker_modes`
    (`EktModeState`) after any plain, life, compact, threaded or GPU call.
  - Traces and `ekt_explain_row` report the mode and the transition
    (`EktTraceEntry.mode_id` / `mode_from_id` / `mode_transition`,
    `EktExplainReport.mode_*`, `EktExplainVerb.mode_term`, all once reserved
    words); `ekt_explain_mode` says why a transition fired or did not.
  - `ekt_brain_mode_id`, `EKT_NAME_MODE`.
  - Replay format 6: `ekt_replay_record_modes` stores each row's mode and
    the check re-decides it bit for bit (older files still load).
  - New lints `unreachable-mode`, `mode-no-legal`, `mode-no-exit`,
    `min-stay-exit`, `mode-condition-range`, `idle-mode-bias`.
  - `examples/stealth_guard_modes.brain` and the golden replay
    `tests/golden/battle-modes.ekreplay`.
  - C ABI stays 1 (struct sizes unchanged, functions only added); decision
    math unchanged (3); every existing golden digest unchanged.
- Lockstep and rollback support (`docs/lockstep.md`).
  - New functions, ABI unchanged (still 1): `ekt_decisions_hash`
    (`ekit_core::decisions_hash`), the per-tick AI state hash over a
    decision array (EKIT-AIHASH v1: integer only, the same on every OS, CPU
    and float mode, about 1 ns a row, written out in the doc with test
    vectors); `ekt_life_hash` (`LifeTable::state_hash`) over the resident
    table's goals, plans, progress, interrupts and memory; `ekt_life_copy`
    (`LifeTable::copy_from`), the allocation-free rollback snapshot /
    restore of a resident table.
- Lockstep demo, `cargo run --release -p ekit-core --example lockstep`
  (`examples/lockstep/`): 4 peers exchanging only inputs run a 200-unit
  battle for 10,000 ticks with 0 desyncs; `--perturb T` feeds one peer a 1
  cm-off input and the desync is found at exactly tick `T` with the first
  differing NPC; `--rollback` predicts late inputs and re-simulates from
  snapshots, and every final decision equals the plain run bit for bit;
  `--cross-platform FILE` writes the per-tick hash log.
  - CI runs all modes on Linux and Windows and diffs the logs across them.
- Perception and memory (optional helpers, outside the think call): a
  per-NPC memory table (`ekt_memory_create`/`_destroy`/`_reset_row`, fixed
  capacity, no per-pulse allocation) holding a suspicion meter, the
  last-known target position and its age, a ring of 8 recent stimuli (sight,
  sound, damage), 16 searched grid cells with decay and 8 known characters
  with familiarity and threat.
  - `ekt_memory_perceive` takes the game's raw world facts
    (`EktPerceiveInput`: position, facing, hearing, damage, up to 4 targets
    with light, cover and the game's own occlusion raycast;
    `EktNoiseEvent`s) and computes `suspicion`, `seen`, `seen_player`,
    `last_seen_age`, `last_seen_dist`, `heard_noise`, `hurt`,
    `searched_nearby`, `has_last_known` and `max_threat`;
    `ekt_memory_write_features` writes them into the raw rows through
    adapter fields named `perceive.<output>` (`ekt_memory_bind`; a misspelt
    one is an adapter error), and `ekt_memory_write_target_features` writes
    `familiarity` and `threat` target features.
  - Vision cone by dot product against given cosines, hearing by squared
    distance, decay by a constant factor (`ekt_memory_half_life_decay`, via
    dmath), values below a floor stored as exact 0: only exact IEEE
    operations, the same bits everywhere.
  - `ekt_memory_propose_search` / `_fill_search` rank the game's search
    spots around the last-known position, skipping searched cells, nearest
    first.
  - `ekt_perceive_vision` / `_hearing` expose the formulas alone;
    `ekt_memory_view`, `_stimulus`, `_known_target`, `_mark_searched`,
    `ekt_perception_output_name`.
  - Replay format 7: `ekt_memory_perceive_recorded` stores each perceive
    call's inputs and the memory before it, and `ekt_replay_check_file`
    re-perceives, checks the written features bit for bit and re-decides
    (logs without perception are still written as format 6).
  - `examples/stealth_guard_perception.brain` (+ `.adapter`),
    `examples/companion_perception.brain`, the golden replay
    `tests/golden/battle-perception.ekreplay` and a 10,000-pulse decay
    digest checked on every CI platform.
  - New `CoreError::InvalidInput`.
  - C ABI stays 1 (functions and structs only added); decision math
    unchanged (3); every existing golden digest unchanged.
- `ekt_explain_row`: every term behind every verb's score, the engine's own
  probability and decision, for debuggers.
- `variety = N` with a per-row `variety_seed`: pick among the N most likely
  verbs, bit-identically everywhere (seed 0 keeps the best verb).
- Brain composition: `include`, `const` / `$NAME`, `override action`.
- Per-NPC parameters: `feature <f> <w> [curve ...] times <param>` multiplies
  a feature by another feature the game supplies per NPC (`bravery`,
  `caution`), so one brain plays many personalities.
  - Brain format 13 (older binary brains still load).
- `ekt_brain_name` / `ekt_brain_name_count`: every name a brain holds
  (verbs, features, styles, target features, events, goals, input columns)
  by kind and index, so a binding can name a decision's `action_id`.
- `ekt_brain_lint`: lines that load fine but a call may not use (`remember`
  and goals on a plain think call, features nothing weighs, unused events).
- `ekt_thinker_think_compact`: a batch as flat arrays of 96-byte rows plus
  only the targets, waypoints and legal verbs each NPC has (208 bytes for an
  NPC with 3 targets instead of 1,156), deciding bit for bit as full rows.
- Coverage-guided fuzzing (`fuzz/`, cargo-fuzz) of every parser of untrusted
  input, run in CI.
  - Fixes from it: a brain text is at most 1 MiB (`MAX_BRAIN_TEXT_BYTES`)
    after `include` and `const`, a `const` value at most 64 bytes; `include`
    and the file loaders read only regular files (`include /dev/zero` ran
    out of memory, a FIFO hung); `override action` is linear (a long
    override block was quadratic).

## 0.1.0 (2026-11-01)

First public release (tag `v0.1.0`).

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
