#!/usr/bin/env bash
# Package one release archive of the ekt C library.
#
#   scripts/package-release.sh VERSION TARGET LIBDIR [BINDIR] OUTDIR
#
#   VERSION  the release version without the v (0.1.0)
#   TARGET   the archive's platform name, e.g. linux-x86_64,
#            linux-x86_64-cpu, macos-universal, windows-x86_64-cpu,
#            android-arm64-cpu, wasm32-wasip1-cpu
#   LIBDIR   where the built libraries are (target/<triple>/release); every
#            one of libekt.so libekt.a libekt.dylib ekt.dll ekt.dll.lib
#            ekt.lib ekt.pdb ekt.wasm found there is packaged
#   BINDIR   (optional, "-" for none) where ekt-host / ekt-host.exe is
#   OUTDIR   where the archive goes
#
# Writes OUTDIR/ekit-VERSION-TARGET.tar.gz (OUTDIR/...zip for windows-*) with:
#   include/ekt.h, include/ekt_core.h, include/ekt_experimental.h
#   lib/<the libraries>          bin/ekt-host (full builds)
#   README.md, LICENSE-MIT, LICENSE-APACHE, NOTICE, SECURITY.md
#   CHANGELOG.md                 the section for VERSION (else Unreleased)
#   BUILD-INFO.txt               version, commit, target, ABI and format numbers
#   docs/, examples/c/*.c, examples/*.brain and *.adapter (the C examples
#   run from the archive root with their default paths)
# and prints the archive's path.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"

if [ "$#" -eq 4 ]; then
  version=$1 target=$2 libdir=$3 bindir=- outdir=$4
elif [ "$#" -eq 5 ]; then
  version=$1 target=$2 libdir=$3 bindir=$4 outdir=$5
else
  sed -n '2,24p' "$0" >&2
  exit 2
fi

name="ekit-$version-$target"
mkdir -p "$outdir"
outdir="$(cd "$outdir" && pwd)"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
d="$stage/$name"
mkdir -p "$d/include" "$d/lib" "$d/examples/c"

cp "$root/crates/ekit-ffi/include/ekt.h" "$d/include/"
for h in ekt_core.h ekt_experimental.h; do
  if [ -f "$root/crates/ekit-ffi/include/$h" ]; then
    cp "$root/crates/ekit-ffi/include/$h" "$d/include/"
  fi
done

found=0
for f in libekt.so libekt.a libekt.dylib ekt.dll ekt.dll.lib ekt.lib ekt.pdb ekt.wasm; do
  if [ -f "$libdir/$f" ]; then
    cp "$libdir/$f" "$d/lib/"
    found=$((found + 1))
  fi
done
if [ "$found" -eq 0 ]; then
  echo "::error::no ekt library in $libdir" >&2
  exit 1
fi

if [ "$bindir" != "-" ]; then
  mkdir -p "$d/bin"
  for f in ekt-host ekt-host.exe; do
    if [ -f "$bindir/$f" ]; then cp "$bindir/$f" "$d/bin/"; fi
  done
fi

for f in README.md LICENSE-MIT LICENSE-APACHE NOTICE SECURITY.md; do
  if [ -f "$root/$f" ]; then cp "$root/$f" "$d/"; fi
done
if [ -d "$root/docs" ]; then
  # The release process is for maintainers, not for people linking the library.
  cp -r "$root/docs" "$d/docs"
  rm -f "$d/docs/releasing.md"
fi
cp "$root"/crates/ekit-ffi/examples/c/*.c "$d/examples/c/"
cp "$root"/examples/*.brain "$root"/examples/*.adapter "$d/examples/" 2>/dev/null || true

{
  echo "# Ekit $version"
  echo
  echo "Release notes for this version. The full history is CHANGELOG.md in the"
  echo "source repository."
  echo
  "$root/scripts/changelog-excerpt.sh" "$version" 2>/dev/null \
    || "$root/scripts/changelog-excerpt.sh" Unreleased 2>/dev/null \
    || echo "(no changelog section for $version)"
} > "$d/CHANGELOG.md"

const() { sed -n "s/^pub const $2: u32 = \([0-9]*\);/\1/p" "$root/$1"; }
{
  echo "ekit $version"
  echo "target:         $target"
  echo "commit:         $(git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "rustc:          $(rustc --version 2>/dev/null || echo unknown)"
  echo "C ABI:          $(const crates/ekit-ffi/src/lib.rs EKT_ABI_VERSION)  (check ekt_abi_version() == EKT_ABI_VERSION)"
  echo "brain format:   $(const crates/ekit-core/src/brain.rs BRAIN_FORMAT_VERSION)"
  echo "replay format:  $(const crates/ekit-core/src/replay.rs REPLAY_FORMAT_VERSION)"
  echo "decision math:  $(const crates/ekit-core/src/dmath.rs DECISION_MATH_VERSION)"
  case "$target" in
    *-cpu) echo "build:          CPU-only (cargo build -p ekit-ffi --release --no-default-features)" ;;
    *) echo "build:          full (GPU engine + ekt-host helper; cargo build -p ekit-ffi -p ekit-remote --release --features ekit-ffi/gpu,ekit-ffi/remote)" ;;
  esac
  echo
  echo "files (SHA-256):"
  dirs=(lib)
  if [ -d "$d/bin" ]; then dirs+=(bin); fi
  (cd "$d" && find "${dirs[@]}" -type f | LC_ALL=C sort | while read -r f; do
    if command -v sha256sum >/dev/null; then sha256sum "$f"; else shasum -a 256 "$f"; fi
  done)
} > "$d/BUILD-INFO.txt"

cd "$stage"
case "$target" in
  windows-*)
    archive="$outdir/$name.zip"
    rm -f "$archive"
    if command -v 7z >/dev/null; then 7z a -tzip "$archive" "$name" >/dev/null; else zip -qr "$archive" "$name"; fi
    ;;
  *)
    archive="$outdir/$name.tar.gz"
    tar -czf "$archive" "$name"
    ;;
esac
echo "$archive"
