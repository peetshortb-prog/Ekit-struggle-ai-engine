#!/usr/bin/env bash
# Release discipline checks: the numbers a release carries agree with each
# other. See docs/releasing.md.
#
#   scripts/check-version.sh            pull-request mode
#   scripts/check-version.sh v0.1.0     release mode (the tag being released)
#
# Both modes check:
#   * the workspace version (Cargo.toml [workspace.package]) is semver
#     MAJOR.MINOR.PATCH[-PRE], and every workspace crate inherits it;
#   * Cargo.lock records that version for ekit-core, ekit-ffi and ekit-remote;
#   * EKT_ABI_VERSION is the same in crates/ekit-ffi/src/lib.rs,
#     include/ekt.h and include/ekt_core.h;
#   * the format constants (brain, replay, decision math, train) are readable,
#     and printed, so a release log records them.
# Pull-request mode also wants CHANGELOG.md to have a `## Unreleased` section
# or a section for the workspace version.
# Release mode wants the tag to be exactly `v<workspace version>`, and
# CHANGELOG.md to have a `## <version>` section that is not marked
# "unreleased" and is not empty.
set -euo pipefail

cd "$(dirname "$0")/.."

fail=0
err() { echo "::error::$*"; fail=1; }
note() { echo "  $*"; }

tag="${1:-}"

# --- workspace version -----------------------------------------------------
version=$(awk '
  /^\[workspace\.package\]/ { inws = 1; next }
  /^\[/ { inws = 0 }
  inws && /^version *=/ { gsub(/.*= *"|".*/, ""); print; exit }
' Cargo.toml)
if [ -z "$version" ]; then
  err "Cargo.toml: no version in [workspace.package]"
  exit 1
fi
semver='^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9A-Za-z.-]+)?$'
if ! [[ "$version" =~ $semver ]]; then
  err "workspace version '$version' is not MAJOR.MINOR.PATCH[-PRE]"
fi
echo "workspace version: $version"

for manifest in crates/*/Cargo.toml; do
  if ! grep -qE '^version\.workspace *= *true' "$manifest"; then
    own=$(sed -n 's/^version *= *"\(.*\)"/\1/p' "$manifest" | head -n 1)
    if [ "$own" != "$version" ]; then
      err "$manifest: version '${own:-?}' is neither 'version.workspace = true' nor $version"
    fi
  fi
done

for crate in ekit-core ekit-ffi ekit-remote; do
  locked=$(awk -v c="$crate" '
    $0 == "name = \"" c "\"" { getline; gsub(/version = |"/, ""); print; exit }
  ' Cargo.lock)
  if [ "$locked" != "$version" ]; then
    err "Cargo.lock: $crate is '${locked:-missing}', not $version (run cargo update -w)"
  fi
done

# --- C ABI number ----------------------------------------------------------
abi_rs=$(sed -n 's/^pub const EKT_ABI_VERSION: u32 = \([0-9]*\);/\1/p' crates/ekit-ffi/src/lib.rs)
abi_h=$(sed -n 's/^#define EKT_ABI_VERSION \([0-9]*\)$/\1/p' crates/ekit-ffi/include/ekt.h)
echo "C ABI version: ${abi_rs:-?} (lib.rs), ${abi_h:-?} (ekt.h)"
[ -n "$abi_rs" ] || err "crates/ekit-ffi/src/lib.rs: no EKT_ABI_VERSION"
[ "$abi_rs" = "$abi_h" ] || err "EKT_ABI_VERSION: lib.rs says '$abi_rs', ekt.h says '$abi_h'"
if [ -f crates/ekit-ffi/include/ekt_core.h ]; then
  abi_core=$(sed -n 's/^#define EKT_ABI_VERSION \([0-9]*\)$/\1/p' crates/ekit-ffi/include/ekt_core.h)
  [ "$abi_rs" = "$abi_core" ] || err "EKT_ABI_VERSION: lib.rs says '$abi_rs', ekt_core.h says '$abi_core'"
fi
# The C ABI number and the crate major version move independently (see
# docs/releasing.md), but a 1.x crate must not ship ABI 0.
major=${version%%.*}
if [ "$major" -ge 1 ] && [ "${abi_rs:-0}" -lt 1 ]; then
  err "crate $version ships C ABI ${abi_rs:-?}: a 1.0 release needs a frozen ABI (>= 1)"
fi

# --- format numbers (printed for the record) --------------------------------
const() { sed -n "s/^pub const $2: u32 = \([0-9]*\);/\1/p" "$1"; }
brain=$(const crates/ekit-core/src/brain.rs BRAIN_FORMAT_VERSION)
replay=$(const crates/ekit-core/src/replay.rs REPLAY_FORMAT_VERSION)
dmath=$(const crates/ekit-core/src/dmath.rs DECISION_MATH_VERSION)
train=$(const crates/ekit-core/src/train.rs TRAIN_FORMAT_VERSION)
note "brain format:  ${brain:-?}"
note "replay format: ${replay:-?}"
note "decision math: ${dmath:-?}"
note "train format:  ${train:-?}"
for pair in "brain:$brain" "replay:$replay" "decision math:$dmath"; do
  [ -n "${pair#*:}" ] || err "could not read the ${pair%%:*} version constant"
done

# --- changelog -------------------------------------------------------------
esc=${version//./\\.}
# `## 0.1.0`, `## [0.1.0]`, `## v0.1.0`, optionally followed by a date.
heading_re="^## \[?v?$esc\]?([[:space:]]|$)"
if [ -n "$tag" ]; then
  if [ "$tag" != "v$version" ]; then
    err "tag '$tag' does not match the workspace version (expected v$version)"
  fi
  line=$(grep -nE "$heading_re" CHANGELOG.md | head -n 1 || true)
  if [ -z "$line" ]; then
    err "CHANGELOG.md has no '## $version' section"
  else
    if echo "${line#*:}" | grep -qi unreleased; then
      err "CHANGELOG.md: '${line#*:}' is still marked unreleased; give it the release date"
    fi
    if [ -z "$(scripts/changelog-excerpt.sh "$version" | grep -v '^[[:space:]]*$' | sed 1d)" ]; then
      err "CHANGELOG.md: the $version section is empty"
    fi
  fi
else
  if ! grep -qE "^## Unreleased|$heading_re" CHANGELOG.md; then
    err "CHANGELOG.md needs a '## Unreleased' section (or '## $version')"
  fi
fi

if [ "$fail" -ne 0 ]; then
  echo "version check failed (see docs/releasing.md)"
  exit 1
fi
echo "ok: version check passed${tag:+ for $tag}"
