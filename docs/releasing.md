# Releasing Fatelock

For maintainers. How versions are numbered, what bumps which number, how a
release is cut, and what the release workflow needs.

## The short version: rc1, then 1.0

The release manager does the steps marked **release manager**; any
maintainer does the rest. Nothing is public until step 9 (rc1) or step 15
(1.0), and every step before it can be undone by closing a pull request or
deleting a draft.

**Release candidate `1.0.0-rc.1`**

1. Maintainer: a pull request "Release 1.0.0-rc.1": `Cargo.toml` version
   `1.0.0-rc.1`, `cargo update -w`, and in `CHANGELOG.md` the
   `## Unreleased` heading renamed `## 1.0.0-rc.1 (YYYY-MM-DD)` with a new
   empty `## Unreleased` above it. `scripts/check-version.sh v1.0.0-rc.1`
   passes. (The headers carry no release version: `EKT_ABI_VERSION` stays 1.)
2. Automatic: CI, Release checks, the Release dry run (one Linux archive,
   built twice and compared, then unpacked and run) and the README path job
   (the quickstart from a fresh clone) run on that pull request.
3. Maintainer, optional: on a Windows or Linux PC, `scripts/build-release.sh
   --twice` makes the same kind of archive locally and checks it (see "One
   command" below).
4. **Release manager**: merge the pull request once every job is green.
5. **Release manager**: tag the merge commit and push the tag, from an
   up-to-date clone of `main`. For a further candidate:
   `git tag -a v1.0.0-rc.2 -m "Fatelock 1.0.0-rc.2"` and
   `git push origin v1.0.0-rc.2`. (rc.1 was tagged before the rename, with
   the message "Ekit 1.0.0-rc.1".)
6. Automatic: the Release workflow builds every platform, writes
   `SHA256SUMS`, the SBOM and each archive's `BUILD-INFO.txt`, and creates
   a **draft pre-release**. Without certificates it says "signing
   skipped" and the files are unsigned (`BUILD-INFO.txt` says so).
7. Maintainer: download the archive for one platform and `SHA256SUMS`, run
   `sha256sum -c SHA256SUMS --ignore-missing`, then
   `scripts/check-archive.sh <archive>` (it checks every link of the
   archive's markdown and compiles and runs the quickstart and every
   shipped example against the archive only).
8. **Release manager**: read the draft's notes.
9. **Release manager**: press "Publish release" (it stays marked pre-release).

**Release 1.0.0** (after rc1 has been in use; a fix found in rc1 is a new
pull request and, if it is large, an `rc.2` by the same steps)

10. Maintainer: a pull request "Release 1.0.0": version `1.0.0`, `cargo update
    -w`, `## Unreleased` renamed `## 1.0.0 (YYYY-MM-DD)`; that section must
    not be empty (list what changed since rc.1, or "No change since
    1.0.0-rc.1").
11. **Release manager**: merge it when every job is green.
12. **Release manager**, if the certificates exist by then: add the signing secrets
    (table "Secrets" below). Without them 1.0 ships unsigned like rc1.
13. **Release manager**: `git tag -a v1.0.0 -m "Fatelock 1.0.0"` and `git push origin
    v1.0.0`.
14. Automatic and maintainer: as steps 6 and 7 (a normal draft, not a
    pre-release).
15. **Release manager**: publish the draft; then any store upload (Unity Asset
    Store, Fab, the plugin packages of the Workbench release) with the
    project's store accounts.

Only the release manager can: merge, push a tag, publish a release, buy a signing
certificate and add its secrets, and upload to a store. Nothing in the
scripts signs, tags, uploads or publishes.

## One command: `scripts/build-release.sh`

From a clean checkout, with Rust stable, a C and C++ compiler, Python 3.8+
and bash (Git Bash on Windows):

```sh
scripts/build-release.sh            # CPU-only archive for this machine, then the install check
scripts/build-release.sh --twice    # also rebuild in a second folder and require identical bytes
scripts/build-release.sh --full     # also the full library (experimental GPU engine, ekt-host)
```

It runs the same `cargo build` lines as the Release workflow and writes into
`dist/` (an empty folder): the archive (`.tar.gz`, `.zip` on Windows), its
`BUILD-INFO.txt` (provenance: commit and commit date, rustc, cargo, LLVM,
target, features, release profile, build flags, the system libraries a
static link needs, the SHA-256 of every library, and "signing: unsigned"),
a CycloneDX 1.5 SBOM of exactly the crates in that library
(`scripts/sbom.py`: name, version, licence, purl and the Cargo.lock
checksum of each, from `cargo tree` and `cargo metadata`, no extra tool),
and `SHA256SUMS`. Then `scripts/check-archive.sh` unpacks the archive into
an empty folder, checks that every relative link of every markdown file in
it resolves inside it (`scripts/package-links.py`; packing has turned the
links to files that stay in the repository into repository paths), and
compiles and runs the quickstart program (its output must be the
quickstart's) and every other shipped example with the build and run
lines its first comment prints for the archive
(`scripts/archive-examples.py`), against only what the archive holds. The
archive ships the specs, `MEASUREMENTS.md`, the gallery, the census
examples and the golden battles (`golden/`, for `desync_check`) besides
the docs and examples; a CPU-only archive leaves out the four examples
that need the GPU engine or `ekt-host`. The Release dry run runs this script
on Linux for every pull request that touches release files.

The archive is the platform's: `linux-x86_64`, `linux-aarch64`,
`windows-x86_64` (MSVC), `macos-arm64` or `macos-x86_64`. The universal
macOS archive (`lipo`), Android, iOS and WebAssembly are built only by the
Release workflow. CPU-only is the default and what the 1.0 core needs; the
full library (`--features gpu,remote`) is also in the release, marked
experimental.

**Reproducible.** Two builds of one commit on one machine give
byte-identical archives (checked by `--twice`): every time stamp in the
archive is the commit date (`SOURCE_DATE_EPOCH`), entries are sorted and
have no owner (`scripts/make-archive.py`), rustc maps the checkout and
`CARGO_HOME` to `/ekit` and `/cargo` (`--remap-path-prefix`, so no local
path or user name is in a library), and on Windows the linker gets
`/Brepro` (no link time in the DLL). The Release workflow's jobs take the
same settings (`scripts/build-release.sh --print-env`). `ekt.pdb` is not
packaged: with `debug = 0` and `strip` it holds no debug information, only
the linker's command line with the build machine's paths, and it changes
on every link. Not covered: builds on two different machines or toolchains
(the same rustc and the same system linker are needed), and the universal
macOS files (`lipo`, `codesign`) are not compared.

## Four version numbers, four promises

A release carries several version numbers. They answer different questions
and move independently. Every archive's `BUILD-INFO.txt` lists them all.

| Number | Where | Promise | Bumped when |
|---|---|---|---|
| **Release version** (semver, `0.1.0`) | `Cargo.toml` `[workspace.package] version`, the git tag `v0.1.0`, archive names | What changed for someone upgrading | Every release (see below) |
| **C ABI** (`EKT_ABI_VERSION`, now 1) | `crates/ekit-ffi/src/lib.rs`, `include/ekt.h`, `include/ekt_core.h` | A program compiled against `ekt.h` of ABI *N* runs against any library of ABI *N*, without recompiling | Only on a breaking ABI change (removed or changed function, struct size or layout, constant or enumerator value). ABI 1 is frozen: plan never to bump it |
| **Brain format** (`BRAIN_FORMAT_VERSION`, now 19) | `crates/ekit-core/src/brain.rs` | Binary brains this engine writes; it reads formats 9 and up | A new brain feature that changes the binary encoding |
| **Replay format** (`REPLAY_FORMAT_VERSION`, now 13) and **decision math** (`DECISION_MATH_VERSION`, now 3) | `crates/ekit-core/src/replay.rs`, `dmath.rs` | A replay re-decides bit for bit on any machine with the same decision math | Replay: a change to the file layout. Decision math: **any** change that alters a decision, plus re-recording the golden battles (`crates/ekit-core/tests/golden.rs`) |

The training log has its own `TRAIN_FORMAT_VERSION` (`train.rs`), bumped like
the replay format.

### What bumps the release version

Semver, read through the C ABI, because a game links the C library and never
sees the Rust crates (they are `publish = false`):

- **Major** (`1.x` to `2.0`): the C ABI number goes up, or a decision changes
  for an existing brain where the game did not ask for it (decision math
  bump that is not opt-in), or support for reading an older brain or replay
  format is dropped.
- **Minor** (`0.1` to `0.2`, `1.1` to `1.2`): new functions, new constants,
  new meanings for reserved fields (0 keeps the old behaviour), a new brain
  or replay format that old files still load under, new targets.
- **Patch**: fixes that change no decision (or fix a decision that broke the
  determinism contract, documented as such), docs, packaging.

Before 1.0 the same rules apply one place to the right (0.x minor = major),
but the C ABI is already frozen at 1, so in practice 0.x minors only add.

A decision math bump is always called out at the top of the changelog
section: replays recorded before it re-decide differently, and lockstep
games must not mix versions.

### What the checks enforce

- `scripts/check-version.sh` (every pull request, and at release with the
  tag): the workspace version is semver and every crate inherits it;
  `Cargo.lock` agrees; `EKT_ABI_VERSION` is the same in `lib.rs`, `ekt.h` and
  `ekt_core.h`; `CHANGELOG.md` has `## Unreleased` (pull requests) or a
  dated `## X.Y.Z` section that is not empty (release); the tag is exactly
  `v` + the workspace version.
- `scripts/check-abi.py` compares `ekt.h` with two references:
  the base branch's (every pull request, `c-abi` job), which catches a
  change to a value added since the last release, and the latest final
  release tag's (every pull request and every push to `main`,
  `c-abi-release` job), which is the release promise itself. Pre-release
  tags (`v1.0.0-rc.1`) are not compared with: a release candidate promises
  nothing yet, so a fix before 1.0.0 may still change what rc.1 added. In both: every function keeps its
  return and parameter types, every `EKT_*` constant and enumerator keeps its
  value, every struct keeps its size and alignment and every field that keeps
  its name keeps its offset and type (sizes and offsets are compiled, not
  guessed). Additions pass. Renaming a reserved field passes (that is how
  ABI 1 grows). Anything else fails unless `EKT_ABI_VERSION` went up.
  Two enumerators of one enum with the same value always fail, ABI bump or
  not, and so does a new header that does not compile. When the base branch's
  header does not compile, the base comparison is skipped with a warning
  (the script exits 3 and only the `c-abi` job turns that into a pass, so
  the pull request that repairs `main` can merge); the release-tag
  comparison and the duplicate-value check still apply.
  Naming rule: when new fields take words from a reserved array, the array
  that is left gets the next number (`reserved` -> `reserved2`,
  `reserved_tail` -> `reserved_tail2`, then `reserved_tail3`, ...), in the
  Rust struct, the `ekit-core` mirror, both headers, the `EKT_LAYOUT` lines
  in `cbindgen.toml` and `tests/abi_layout.{rs,txt}`. A shrunk array that
  keeps its old name has a new offset and type under that name, and the
  check fails.
  Run it by hand: `python3 scripts/check-abi.py old/ekt.h crates/ekit-ffi/include/ekt.h`.
- `cbindgen` header sync and `ekt_core.h` byte-identity (CI `header` job).
- `cargo deny check` (`deny.toml`): permissive licences only (MIT,
  Apache-2.0, BSD-2-Clause, ISC, Zlib, Unicode-3.0), crates.io only, no
  wildcard versions. RustSec advisories warn on pull requests and **block**
  the release.

`cargo-semver-checks` is not run: it checks the Rust API of crates published
to crates.io, and none of these is; the contract customers depend on is the C
ABI, which `check-abi.py` checks directly and cheaply. If `ekit-core` is ever
published, add `cargo semver-checks --baseline-rev origin/main -p ekit-core`
on pull requests.

## Release checklist

1. **Main is green**: CI, Release checks, and (for a change to the
   packaging) the Release dry run.
2. **Pick the version** with the table above. Look at the changelog's
   `Unreleased` list: any ABI number change, decision math bump, or dropped
   format means a major (a minor before 1.0).
3. **Prepare a pull request** "Release X.Y.Z":
   - `Cargo.toml`: `[workspace.package] version = "X.Y.Z"`, then
     `cargo update -w` so `Cargo.lock` follows.
   - `CHANGELOG.md`: rename `## Unreleased` to `## X.Y.Z (YYYY-MM-DD)`,
     and start a new empty `## Unreleased` above it. A pre-release gets its
     own section (`## 1.0.0-rc.1 (YYYY-MM-DD)`); the final release's
     section (`## 1.0.0`) lists what changed since the last release
     candidate and must not be empty.
   - Format numbers: if `DECISION_MATH_VERSION`, the brain or the replay
     format moved since the last release, say so in the first lines of the
     section.
   - `scripts/check-version.sh vX.Y.Z` passes locally.
4. **Merge it**, check that the C ABI jobs (`c-abi-release` on `main`) are
   green on the commit being tagged, then tag the merge commit and push the
   tag:
   `git tag -a vX.Y.Z -m "Fatelock X.Y.Z" && git push origin vX.Y.Z`.
   A pre-release is `vX.Y.Z-rc.1`: the crate version is `X.Y.Z-rc.1`
   (semver), and the release is drafted as a pre-release. A tag that does
   not match the crate version (for example `v1.0.0-rc.1` pushed while
   `Cargo.toml` still says `0.1.0`) stops the workflow at its first job:
   nothing is built and no draft is made; the release manager deletes the tag
   (`git push origin :refs/tags/v1.0.0-rc.1`) and bumps first.
5. **The Release workflow** builds every target, signs where the secrets are
   set, writes `SHA256SUMS`, the SBOM (`scripts/sbom.py`, every feature and
   target), each archive's `BUILD-INFO.txt` and attestations, and creates a
   **draft** release with every file. Check the run's summary for notices
   ("signing skipped", "no attestations").
6. **Check the draft**: download one archive for your platform, verify
   `sha256sum -c SHA256SUMS --ignore-missing`, run
   `scripts/check-archive.sh <archive>` from a checkout (it unpacks the
   archive, checks its links and compiles and runs the quickstart program
   and every shipped example against it), read the notes.
7. **Publish** the draft from the Releases page. Nothing is public before
   this.
8. **Plugins**: the workbench's release builds its Unity, Unreal and Godot
   packages against this engine tag (`ENGINE_REF` = the tag; see its
   `docs/releasing-plugins.md`).

A rehearsal: Actions, Release, Run workflow, with the tag left empty. It
builds and packages everything from the chosen branch and keeps the files as
the run's artifact; no release is created. Re-running for an existing tag
whose release is still a draft replaces the draft's files; a published
release is never changed (tag a new version instead).

## Targets

| Archive | Runner | Contents |
|---|---|---|
| `linux-x86_64`, `linux-aarch64` (+`-cpu`) | `ubuntu-22.04`, `ubuntu-22.04-arm` (glibc 2.35, so the `.so` loads on older distributions) | `libekt.so`, `libekt.a`; full builds add `bin/ekt-host` |
| `windows-x86_64` (+`-cpu`) | `windows-latest`, MSVC | `ekt.dll`, `ekt.dll.lib` (import library), `ekt.lib` (static, `/MD`); full adds `ekt-host.exe`. Dynamic C runtime: the Visual C++ 2015-2022 redistributable, as every MSVC game has |
| `macos-universal` (+`-cpu`) | `macos-latest`, both architectures merged with `lipo`, deployment target 11.0 | `libekt.dylib` (install name `@rpath/libekt.dylib`), `libekt.a`; full adds `ekt-host` |
| `android-arm64-cpu` | NDK on `ubuntu-latest`, API 24 | `libekt.so`, `libekt.a` |
| `ios-arm64-cpu` | `macos-latest`, iOS 12.0 | `libekt.a` |
| `wasm32-wasip1-cpu`, `wasm32-unknown-unknown-cpu` | `ubuntu-latest` | `libekt.a`, `ekt.wasm` |

Tier 2 targets (Android, iOS, WebAssembly; `docs/determinism.md`) do not stop
a release when their build fails: their archive is left out and the run says
so. Linux, Windows and macOS are required. A manual run can skip macOS and
iOS (the `macos` input) to save macOS minutes; a tag push always builds them.

## Secrets

Add them under the engine repository's Settings, Secrets and variables,
Actions, "New repository secret". Every one is optional: without it the
step is skipped with a notice and the release still drafts.

| Secret | For | What it is |
|---|---|---|
| `AZURE_TENANT_ID` | Windows signing | Entra ID tenant of the app registration |
| `AZURE_CLIENT_ID` | Windows signing | App registration (service principal) with the "Artifact Signing Certificate Profile Signer" role on the signing account |
| `AZURE_CLIENT_SECRET` | Windows signing | A client secret of that app registration |
| `AZURE_SIGNING_ENDPOINT` | Windows signing | The account's region endpoint, e.g. `https://eus.codesigning.azure.net/` |
| `AZURE_SIGNING_ACCOUNT` | Windows signing | The Artifact Signing (formerly Trusted Signing) account name |
| `AZURE_SIGNING_PROFILE` | Windows signing | The certificate profile name (Public Trust) |
| `MACOS_CERTIFICATE_P12_BASE64` | macOS codesign | A "Developer ID Application" certificate with its private key, exported from Keychain Access as `.p12`, then `base64 -i cert.p12` |
| `MACOS_CERTIFICATE_PASSWORD` | macOS codesign | The `.p12` export password |
| `MACOS_SIGNING_IDENTITY` | macOS codesign | e.g. `Developer ID Application: Your Name (TEAMID)` |
| `APPLE_ID` | notarization | The Apple ID email of the developer account |
| `APPLE_TEAM_ID` | notarization | The 10-character team ID |
| `APPLE_APP_PASSWORD` | notarization | An app-specific password for that Apple ID (appleid.apple.com, Sign-In and Security) |

Windows signs `ekt.dll` and `ekt-host.exe` (Authenticode, SHA-256, RFC 3161
timestamp) before they are packaged. macOS signs `libekt.dylib` and
`ekt-host` with the hardened runtime and a timestamp, then (with the Apple
secrets) notarizes them; a bare dylib cannot be stapled, so Gatekeeper checks
the notarization online. Static libraries are not signed on any platform (the
game's own signature covers them once linked).

**Attestations.** `actions/attest-build-provenance` records which workflow
run built each file; verify with `gh attestation verify FILE -R
peetshortb-prog/Ekit-struggle-ai-engine`. GitHub offers attestations on
public repositories and on private ones under GitHub Enterprise Cloud; on a
private repository without it the step fails, the run warns "No
attestations", and the release goes on (`SHA256SUMS` still covers every
file). It starts working, with no change, when the repository goes public.

**Permissions.** The workflow uses only `GITHUB_TOKEN` (contents: write,
id-token: write and attestations: write on the last job only). No personal
token is needed.

## Not in the archive yet

- **A version resource in `ekt.dll`** (VERSIONINFO: the file and product
  version Explorer, installers and WACK show). Not added: `link.exe` takes
  a compiled `.res`, and making one needs either the Windows SDK's `rc.exe`
  at build time (absent on the cross and MinGW builds and on a machine
  with only the Build Tools' linker) or a hand-written `.res` encoder in a
  build script. Either works without a new crate and can be reproducible
  (a `.res` holds no time stamp), but neither has been built and checked
  across the release matrix yet, and the version would then have to agree
  with the archive's (a dev build's `0.1.0-dev.<commit>` has no numeric
  form). Until then the version is in `BUILD-INFO.txt` and the archive's
  name, and `ekt_abi_version()` gives the C ABI.
- PDB or symbol map, Control Flow Guard, CMake / pkg-config descriptors:
  open.
