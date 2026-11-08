# Security

Please report a vulnerability privately, not in a public issue: use GitHub's
"Report a vulnerability" button on this repository (Security tab). Include the
version, platform, and a brain, adapter or replay file that reproduces it if
you have one.

Brain, adapter, replay and training files are parsed as untrusted input; a
file that crashes or hangs the parser is a security bug.

## Fuzzing

Every parser of untrusted input has a coverage-guided fuzz target in
[`fuzz/`](fuzz/) (cargo-fuzz / libFuzzer). Each target parses the bytes and,
when they parse, uses the result a little (a thinker decides a zero row, a
replay re-decides, a round trip must give the same value back), so a crash
past the parser is found too.

| target         | parser                                                        | seeds (`fuzz/corpus/<target>/`)          |
|----------------|---------------------------------------------------------------|------------------------------------------|
| `brain_text`   | `Brain::from_text` (with `const`, `override action`)          | `examples/**/*.brain`                    |
| `brain_binary` | `Brain::from_bytes` (`UAEBRN01`)                              | example brains, golden-replay brains     |
| `adapter_text` | `ObservationAdapter::from_text`                               | `examples/*.adapter`                     |
| `replay`       | `ReplayFile::from_bytes` (`UAEREPL1`), then `replay()`        | one-record cuts of `tests/golden/*`      |
| `train_log`    | `TrainFile::from_bytes` (`UAETRN01`), then `train`            | small recorded logs                      |
| `compose`      | `Brain::load_path` with `include` (up to four files)          | the sniper role over its base, nesting   |
| `remote_proto` | `ekit-remote` wire messages (first byte picks the message)    | one encoded message of each kind         |
| `sync_file`    | `SyncFile::parse` (`EKITSYNC`), then `first_divergence`       | small `.ekitsync` logs (full, hash-only, ring, dropped records) |
| `shares_text`  | `BudgetShares::from_text`, then one frame of slices           | two small share tables                   |

**In CI** (`.github/workflows/fuzz.yml`, every pull request and nightly, Ubuntu,
nightly Rust): all targets are built with AddressSanitizer and debug
assertions, then each runs 60 s from its seeds with `-timeout=10`
(a hang), `-malloc_limit_mb=512` (an oversized allocation) and
`-rss_limit_mb=2048`. A failure uploads the reproducer (`fuzz-crashes`
artifact: `fuzz/artifacts/<target>/crash-*`, `oom-*`, `timeout-*`, and the
log). A manual run (`workflow_dispatch`) takes a longer time per target.
`fuzz/` is its own workspace, so the stable build never sees it.

**Locally** (Linux or macOS):

```sh
rustup toolchain install nightly
cargo install cargo-fuzz
cargo +nightly fuzz list
cargo +nightly fuzz run brain_text -- -max_total_time=300 -malloc_limit_mb=512
```

**Reproduce a crash** from a CI artifact or a report:

```sh
cargo +nightly fuzz run <target> path/to/crash-file        # runs that one input
cargo +nightly fuzz tmin <target> path/to/crash-file       # shrink it
```

The target bodies are plain functions in `fuzz/src/lib.rs`
(`ekit_fuzz::<target>(&bytes)`), so a reproducer can also be turned into a
unit test next to the parser without libFuzzer. Every bug fuzzing found is
pinned by such a test.

Limits that keep parsing bounded: a brain text is at most
`MAX_BRAIN_TEXT_BYTES` (1 MiB) after `include` and `const` are resolved, a
`const` value at most 64 bytes, `include` reads only regular files inside
the folder of the brain being loaded (absolute paths and paths leading above
it are refused), and every
count read from a binary file is checked against a fixed maximum before
anything is allocated.
