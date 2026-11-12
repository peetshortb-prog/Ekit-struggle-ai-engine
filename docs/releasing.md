# Releasing Ekit

For maintainers. How versions are numbered, what bumps which number, how a
release is cut, and what the release workflow needs.

## Four version numbers, four promises

A release carries several version numbers. They answer different questions
and move independently. Every archive's `BUILD-INFO.txt` lists them all.

| Number | Where | Promise | Bumped when |
|---|---|---|---|
| **Release version** (semver, `0.1.0`) | `Cargo.toml` `[workspace.package] version`, the git tag `v0.1.0`, archive names | What changed for someone upgrading | Every release (see below) |
| **C ABI** (`EKT_ABI_VERSION`, now 1) | `crates/ekit-ffi/src/lib.rs`, `include/ekt.h`, `include/ekt_core.h` | A program compiled against `ekt.h` of ABI *N* runs against any library of ABI *N*, without recompiling | Only on a breaking ABI change (removed or changed function, struct size or layout, constant or enumerator value). ABI 1 is frozen: plan never to bump it |
| **Brain format** (`BRAIN_FORMAT_VERSION`, now 14) | `crates/ekit-core/src/brain.rs` | Binary brains this engine writes; it reads formats 9 and up | A new brain feature that changes the binary encoding |
| **Replay format** (`REPLAY_FORMAT_VERSION`) and **decision math** (`DECISION_MATH_VERSION`) | `crates/ekit-core/src/replay.rs`, `dmath.rs` | A replay re-decides bit for bit on any machine with the same decision math | Replay: a change to the file layout. Decision math: **any** change that alters a decision, plus re-recording the golden battles (`crates/ekit-core/tests/golden.rs`) |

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
  change to a value added since the last release, and the latest release
  tag's (every pull request and every push to `main`, `c-abi-release` job),
  which is the release promise itself. In both: every function keeps its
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
   - `CHANGELOG.md`: rename `## Unreleased` to `## X.Y.Z (YYYY-MM-DD)`
     (for 0.1.0, merge it with the existing `## 0.1.0 (unreleased)` section
     into one), and start a new empty `## Unreleased` above it.
   - Format numbers: if `DECISION_MATH_VERSION`, the brain or the replay
     format moved since the last release, say so in the first lines of the
     section.
   - `scripts/check-version.sh vX.Y.Z` passes locally.
4. **Merge it**, check that the C ABI jobs (`c-abi-release` on `main`) are
   green on the commit being tagged, then tag the merge commit and push the
   tag:
   `git tag -a vX.Y.Z -m "Ekit X.Y.Z" && git push origin vX.Y.Z`.
   A pre-release is `vX.Y.Z-rc.1` (the release is marked pre-release).
5. **The Release workflow** builds every target, signs where the secrets are
   set, writes `SHA256SUMS`, the SBOM and attestations, and creates a
   **draft** release with every file. Check the run's summary for notices
   ("signing skipped", "no attestations").
6. **Check the draft**: download one archive for your platform, verify
   `sha256sum -c SHA256SUMS --ignore-missing`, link a C example against it
   (`examples/c/think_cpu.c`, see its header comment), read the notes.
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
| `windows-x86_64` (+`-cpu`) | `windows-latest`, MSVC | `ekt.dll`, `ekt.dll.lib` (import library), `ekt.lib` (static, `/MD`), `ekt.pdb` when the profile emits one; full adds `ekt-host.exe`. Dynamic C runtime: the Visual C++ 2015-2022 redistributable, as every MSVC game has |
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
