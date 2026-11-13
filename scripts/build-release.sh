#!/usr/bin/env bash
# One command: the release archive of the ekt C library for this machine,
# built and packed the way the Release workflow does it, then checked.
#
#   scripts/build-release.sh [--full] [--version V] [--out DIR] [--no-check] [--twice]
#   scripts/build-release.sh --print-env
#
# From a clean checkout, with Rust (the version CI uses: stable), a C and
# C++ compiler, Python 3.8+ and bash. Writes into DIR (default dist/, which
# must be empty or missing):
#   ekit-V-T-cpu.{tar.gz|zip}       the CPU-only library (the default build,
#                                   what the 1.0 core needs), headers,
#                                   licences, NOTICE, changelog excerpt,
#                                   docs, quickstart and C/C++ examples
#   ekit-V-T-cpu.BUILD-INFO.txt     provenance (also inside the archive):
#                                   commit and date, toolchain, target,
#                                   features, flags, "unsigned"
#   ekit-V-T-cpu.cdx.json           SBOM, CycloneDX 1.5 (scripts/sbom.py)
#   SHA256SUMS                      of every file above
# With --full, also ekit-V-T.* : the full library (experimental GPU engine
# and the ekt-host helper process, `--features gpu,remote`), as released
# next to the CPU-only one.
#
#   T  the host platform: linux-x86_64, linux-aarch64, windows-x86_64,
#      macos-arm64 or macos-x86_64 (the release's macos-universal archive
#      merges both with lipo; that stays in .github/workflows/release.yml)
#   V  --version, else the Cargo.toml version when HEAD is tagged
#      v<that version>, else <version>-dev.<commit> (what a rehearsal says)
#
# Then, unless --no-check, scripts/check-archive.sh unpacks every archive
# into an empty folder and compiles and runs the quickstart program, the
# 1.0 core smoke test and the C++ lockstep sample against only what is in
# it. --twice builds a second time in another target folder and fails
# unless the archives are byte-identical (reproducibility).
#
# Reproducible: SOURCE_DATE_EPOCH is the commit's date; rustc gets
# --remap-path-prefix for this checkout and CARGO_HOME (no local path ends
# up in a library), and on Windows the linker gets /Brepro (no link time in
# the DLL). --print-env prints those settings as KEY=VALUE lines, for
# $GITHUB_ENV in the release jobs that build without this script.
# Nothing is signed (there is no certificate yet), tagged or uploaded.
# CARGO_BUILD_JOBS limits the build's parallelism; TMPDIR is where the check
# unpacks.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

full=0 version= out=dist check=1 twice=0 print_env=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --full) full=1 ;;
    --version) version=${2:?--version needs a value}; shift ;;
    --out) out=${2:?--out needs a folder}; shift ;;
    --no-check) check=0 ;;
    --twice) twice=1 ;;
    --print-env) print_env=1 ;;
    -h | --help) sed -n '2,45p' "$0"; exit 0 ;;
    *) echo "build-release.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

say() { echo "==> $*"; }
# A native path for rustc (C:\... on Windows, where bash says /c/...).
native() { if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else echo "$1"; fi; }

triple=$(rustc -vV | tr -d '\r' | sed -n 's/^host: //p')
case "$triple" in
  x86_64-unknown-linux-gnu) plat=linux-x86_64 ;;
  aarch64-unknown-linux-gnu) plat=linux-aarch64 ;;
  x86_64-pc-windows-msvc) plat=windows-x86_64 ;;
  aarch64-apple-darwin) plat=macos-arm64 ;;
  x86_64-apple-darwin) plat=macos-x86_64 ;;
  *) echo "build-release.sh: no release archive for host $triple" >&2; exit 1 ;;
esac

# --- the reproducible build settings ----------------------------------------
SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)
export SOURCE_DATE_EPOCH
cargo_home=${CARGO_HOME:-$HOME/.cargo}
flags=("--remap-path-prefix=$(native "$root")=/ekit" "--remap-path-prefix=$(native "$cargo_home")=/cargo")
words="--remap-path-prefix <checkout>=/ekit --remap-path-prefix <CARGO_HOME>=/cargo"
case "$triple" in
  *-windows-msvc)
    flags+=("-Clink-arg=/Brepro")
    words="$words -Clink-arg=/Brepro"
    ;;
esac
CARGO_ENCODED_RUSTFLAGS=$(IFS=$'\x1f'; echo "${flags[*]}")
export CARGO_ENCODED_RUSTFLAGS
EKT_BUILD_FLAGS="RUSTFLAGS: $words"
export EKT_BUILD_FLAGS

if [ "$print_env" = 1 ]; then
  echo "SOURCE_DATE_EPOCH=$SOURCE_DATE_EPOCH"
  echo "CARGO_ENCODED_RUSTFLAGS=$CARGO_ENCODED_RUSTFLAGS"
  echo "EKT_BUILD_FLAGS=$EKT_BUILD_FLAGS"
  exit 0
fi
if [ -n "${RUSTFLAGS:-}" ]; then
  echo "::warning::RUSTFLAGS is set ('$RUSTFLAGS') and is ignored: a release build uses only the flags above"
fi

# --- version ------------------------------------------------------------------
crate=$(awk '/^\[workspace\.package\]/ { on = 1; next } /^\[/ { on = 0 }
             on && /^version *=/ { gsub(/.*= *"|".*/, ""); print; exit }' Cargo.toml)
if [ -z "$version" ]; then
  if [ "$(git describe --exact-match --tags HEAD 2>/dev/null || true)" = "v$crate" ]; then
    version=$crate
  else
    version="$crate-dev.$(git rev-parse --short=7 HEAD)"
  fi
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "::warning::uncommitted changes to tracked files: BUILD-INFO.txt will say so; a release is built from a clean checkout"
fi

if [ -d "$out" ] && [ -n "$(ls -A "$out")" ]; then
  echo "build-release.sh: $out is not empty; give an empty or new folder (--out)" >&2
  exit 1
fi
mkdir -p "$out"
out="$(cd "$out" && pwd)"

tdir=${EKT_RELEASE_TARGET_DIR:-$root/target/release-dist}
export EKT_TRIPLE=$triple

# build KIND TARGET_DIR: the same cargo lines as release.yml.
build() {
  case "$1" in
    cpu) cargo build --locked --release -p ekit-ffi --no-default-features --features alloc-hooks --target "$triple" --target-dir "$2" ;;
    full) cargo build --locked --release -p ekit-ffi -p ekit-remote --features ekit-ffi/gpu,ekit-ffi/remote --target "$triple" --target-dir "$2" ;;
  esac
}
# native_libs KIND TARGET_DIR: the system libraries a program that links the
# static library needs (rustc --print native-static-libs; a debug build of
# the library in a folder of its own, so the release build is not redone).
native_libs() {
  local f=(--no-default-features --features alloc-hooks)
  if [ "$1" = full ]; then f=(--features gpu,remote); fi
  cargo rustc --locked --color never -p ekit-ffi "${f[@]}" --lib --target "$triple" --target-dir "$2" \
    -- --print native-static-libs 2>&1 | tr -d '\r' | sed -n 's/.*native-static-libs: //p' | tail -n 1
}
# package KIND TARGET_DIR OUTDIR: prints the archive's path.
package() {
  local r="$2/$triple/release"
  case "$1" in
    cpu) scripts/package-release.sh "$version" "$plat-cpu" "$r" "$3" | tail -n 1 ;;
    full) scripts/package-release.sh "$version" "$plat" "$r" "$r" "$3" | tail -n 1 ;;
  esac
}
py() {
  local p
  for p in "${PYTHON:-}" python3 python; do
    if [ -n "$p" ] && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 8))' >/dev/null 2>&1; then
      "$p" "$@"
      return
    fi
  done
  echo "build-release.sh needs Python 3.8 or later (set PYTHON)" >&2
  return 1
}

kinds=(cpu)
if [ "$full" = 1 ]; then kinds+=(full); fi

say "ekit $version for $plat ($triple), commit $(git rev-parse --short=12 HEAD), $(rustc --version)"
archives=()
for k in "${kinds[@]}"; do
  say "build ($k)"
  start=$(date +%s)
  build "$k" "$tdir/$k"
  say "built $k in $(($(date +%s) - start)) s"
  EKT_NATIVE_LIBS=$(native_libs "$k" "$tdir/native-libs-$k")
  [ -n "$EKT_NATIVE_LIBS" ] || { echo "build-release.sh: no native-static-libs line" >&2; exit 1; }
  export EKT_NATIVE_LIBS
  a=$(package "$k" "$tdir/$k" "$out")
  archives+=("$a")
  base=${a%.tar.gz}; base=${base%.zip}
  if [ "$k" = full ]; then sflag=--full; else sflag=; fi
  py scripts/sbom.py --out "$base.cdx.json" --triple "$triple" $sflag --version "$version"
done

(cd "$out" && sha256sum -- * | LC_ALL=C sort -k 2 > "$tdir/SHA256SUMS" && mv "$tdir/SHA256SUMS" SHA256SUMS && sha256sum -c --quiet SHA256SUMS)
say "files in $out:"
(cd "$out" && ls -l)

if [ "$twice" = 1 ]; then
  second="$tdir-again"
  again=$(mktemp -d)
  for k in "${kinds[@]}"; do
    say "second build ($k), in $second/$k"
    rm -rf "${second:?}/$k"
    build "$k" "$second/$k"
    EKT_NATIVE_LIBS=$(native_libs "$k" "$tdir/native-libs-$k")
    export EKT_NATIVE_LIBS
    b=$(package "$k" "$second/$k" "$again")
    a="$out/$(basename "$b")"
    if cmp -s "$a" "$b"; then
      say "reproducible: $(basename "$a") is byte-identical from two target folders"
    else
      echo "::error::not reproducible: $(basename "$a") differs between two builds of one commit" >&2
      cmp "$a" "$b" || true
      rm -rf "$again"
      exit 1
    fi
  done
  rm -rf "$again"
fi

if [ "$check" = 1 ]; then
  for a in "${archives[@]}"; do
    scripts/check-archive.sh "$a"
  done
fi
say "done: $out (unsigned; nothing tagged, uploaded or published)"
