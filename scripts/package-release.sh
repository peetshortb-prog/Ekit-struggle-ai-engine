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
#            ekt.lib ekt.wasm found there is packaged (not ekt.pdb: with
#            debug = 0 and strip it holds no debug information, only the
#            linker command line with the build machine's paths, and it
#            differs on every link, which would make the archive unreproducible)
#   BINDIR   (optional, "-" for none) where ekt-host / ekt-host.exe is
#   OUTDIR   where the archive goes
#
# Writes OUTDIR/ekit-VERSION-TARGET.tar.gz (OUTDIR/...zip for windows-*), and
# a copy of its BUILD-INFO.txt beside it (ekit-VERSION-TARGET.BUILD-INFO.txt),
# the archive holding:
#   include/ekt.h, include/ekt_core.h, include/ekt_experimental.h
#   lib/<the libraries>          bin/ekt-host (full builds)
#   README.md, LICENSE-MIT, LICENSE-APACHE, NOTICE, SECURITY.md,
#   MEASUREMENTS.md, CONTRIBUTING.md, CLA.md, CLA-entity.md
#   CHANGELOG.md                 the section for VERSION (else Unreleased)
#   spec/*.md                    the file formats and the decision math
#   gallery/, examples/census/   the brain gallery and the census examples
#   THIRD-PARTY-LICENSES.txt     the licence texts of the crates linked into
#                                the library, and
#   THIRD-PARTY-LICENSES-rust-std.html  the Rust standard library's notices
#                                (scripts/third-party-licenses.py)
#   golden/                      the golden battles and digests.txt (what
#                                examples/c/desync_check.c re-decides)
#   BUILD-INFO.txt               provenance: version, commit and its date,
#                                toolchain, target, features, build flags,
#                                signing, ABI and format numbers, and the
#                                SHA-256 of every library
#   docs/, examples/c/*.c, examples/cpp/*.cpp, examples/*.brain and *.adapter
#   (each example's first comment prints its build and run lines for the
#   archive, run from its top folder; a CPU-only archive leaves out the
#   four that need the GPU engine or ekt-host);
#   examples/c/first_decision.c is the quickstart's program, taken from
#   docs/quickstart.md
# A relative link of a shipped markdown file whose target is not in the
# archive (the conformance vectors, the fuzz seeds, the Rust samples, the
# release process) is turned into text naming its repository path
# (scripts/package-links.py), so no link in the archive is dead.
# and prints the archive's path.
#
# The archive is reproducible: entries sorted, every time stamp the commit
# date (SOURCE_DATE_EPOCH, else the commit's), no owner names
# (scripts/make-archive.py, Python 3.8+; PYTHON chooses one). Optional
# environment, written into BUILD-INFO.txt (scripts/build-release.sh sets
# the first three): EKT_TRIPLE (the Rust target), EKT_BUILD_FLAGS (the
# RUSTFLAGS in words), EKT_NATIVE_LIBS (what a program linking the static
# library adds after it), EKT_SIGNING (what signed the libraries; default
# "unsigned").
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"

if [ "$#" -eq 4 ]; then
  version=$1 target=$2 libdir=$3 bindir=- outdir=$4
elif [ "$#" -eq 5 ]; then
  version=$1 target=$2 libdir=$3 bindir=$4 outdir=$5
else
  sed -n '2,43p' "$0" >&2
  exit 2
fi

# A Python 3.8+ (on Windows "python3" can be the Store stub, which only prints).
py() {
  local p
  for p in "${PYTHON:-}" python3 python; do
    if [ -n "$p" ] && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 8))' >/dev/null 2>&1; then
      "$p" "$@"
      return
    fi
  done
  echo "::error::package-release.sh needs Python 3.8 or later (set PYTHON)" >&2
  return 1
}

if [ -z "${SOURCE_DATE_EPOCH:-}" ]; then
  SOURCE_DATE_EPOCH=$(git -C "$root" log -1 --format=%ct 2>/dev/null || echo 946684800)
fi
export SOURCE_DATE_EPOCH

name="ekit-$version-$target"
mkdir -p "$outdir"
outdir="$(cd "$outdir" && pwd)"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
d="$stage/$name"
mkdir -p "$d/include" "$d/lib" "$d/examples/c" "$d/examples/cpp"

cp "$root/crates/ekit-ffi/include/ekt.h" "$d/include/"
for h in ekt_core.h ekt_experimental.h; do
  if [ -f "$root/crates/ekit-ffi/include/$h" ]; then
    cp "$root/crates/ekit-ffi/include/$h" "$d/include/"
  fi
done

found=0
for f in libekt.so libekt.a libekt.dylib ekt.dll ekt.dll.lib ekt.lib ekt.wasm; do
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

for f in README.md LICENSE-MIT LICENSE-APACHE NOTICE SECURITY.md MEASUREMENTS.md \
         CONTRIBUTING.md CLA.md CLA-entity.md; do
  if [ -f "$root/$f" ]; then cp "$root/$f" "$d/"; fi
done
# Tracked files only (a stray local file never ships).
git -C "$root" ls-files -- spec gallery examples/census | while read -r f; do
  mkdir -p "$d/$(dirname "$f")"
  cp "$root/$f" "$d/$f"
done
mkdir -p "$d/golden"
git -C "$root" ls-files -- crates/ekit-core/tests/golden | while read -r f; do
  cp "$root/$f" "$d/golden/"
done
if [ -d "$root/docs" ]; then
  # The release process is for maintainers, not for people linking the library.
  cp -r "$root/docs" "$d/docs"
  rm -f "$d/docs/releasing.md"
fi
for f in "$root"/crates/ekit-ffi/examples/c/*.c "$root"/crates/ekit-ffi/examples/cpp/*.cpp; do
  case "$target" in
    *-cpu) if grep -q 'Shipped in the full archives only' "$f"; then continue; fi ;;
  esac
  case "$f" in
    *.c) cp "$f" "$d/examples/c/" ;;
    *) cp "$f" "$d/examples/cpp/" ;;
  esac
done
# The quickstart's program, exactly as docs/quickstart.md prints it.
"$root/scripts/doc-block.sh" "$root/docs/quickstart.md" c 1 > "$d/examples/c/first_decision.c"
cp "$root"/examples/*.brain "$root"/examples/*.adapter "$d/examples/" 2>/dev/null || true

{
  echo "# Fatelock $version"
  echo
  echo "Release notes for this version. The full history is CHANGELOG.md in the"
  echo "source repository."
  echo
  "$root/scripts/changelog-excerpt.sh" "$version" 2>/dev/null \
    || "$root/scripts/changelog-excerpt.sh" Unreleased 2>/dev/null \
    || echo "(no changelog section for $version)"
} > "$d/CHANGELOG.md"
py "$root/scripts/package-links.py" rewrite "$d" >&2
# The licences of what is linked in: the archive's features and target.
lic=(--out "$d")
case "$target" in *-cpu) ;; *) lic+=(--full) ;; esac
if [ -n "${EKT_TRIPLE:-}" ]; then lic+=(--triple "${EKT_TRIPLE%% *}"); fi
py "$root/scripts/third-party-licenses.py" "${lic[@]}" >&2

const() { sed -n "s/^pub const $2: u32 = \([0-9]*\);/\1/p" "$root/$1"; }
# [profile.release] of Cargo.toml as key=value pairs.
profile() {
  awk '/^\[profile\.release\]/ { on = 1; next } /^\[/ { on = 0 }
       on && /^[a-z-]+ *=/ { gsub(/[ "]/, ""); printf "%s ", $0 }' "$root/Cargo.toml"
}
iso_date() { date -u -d "@$1" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -r "$1" +%Y-%m-%dT%H:%M:%SZ; }
rustc_v=$(rustc -vV 2>/dev/null | tr -d '\r' || true)
if [ -n "$(git -C "$root" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
  tree="modified (uncommitted changes to tracked files: not a release build)"
else
  tree=clean
fi
{
  echo "ekit $version"
  echo "target:         $target${EKT_TRIPLE:+ ($EKT_TRIPLE)}"
  echo "commit:         $(git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "commit date:    $(iso_date "$SOURCE_DATE_EPOCH") (SOURCE_DATE_EPOCH=$SOURCE_DATE_EPOCH, every time stamp in this archive)"
  echo "source tree:    $tree"
  echo "rustc:          $(echo "$rustc_v" | sed -n 1p)"
  echo "rustc host:     $(echo "$rustc_v" | sed -n 's/^host: //p'), LLVM $(echo "$rustc_v" | sed -n 's/^LLVM version: //p')"
  echo "cargo:          $(cargo --version 2>/dev/null | tr -d '\r' || echo unknown)"
  echo "release profile: $(profile)"
  echo "build flags:    ${EKT_BUILD_FLAGS:-(none recorded)}"
  echo "static link:    lib/$(cd "$d/lib" && ls libekt.a ekt.lib 2>/dev/null | head -n 1) ${EKT_NATIVE_LIBS:-(system libraries not recorded: cargo rustc -p ekit-ffi --release --lib -- --print native-static-libs)}"
  echo "signing:        ${EKT_SIGNING:-unsigned (no code-signing certificate yet; check the files against SHA256SUMS)}"
  echo "C ABI:          $(const crates/ekit-ffi/src/lib.rs EKT_ABI_VERSION)  (check ekt_abi_version() == EKT_ABI_VERSION)"
  echo "brain format:   $(const crates/ekit-core/src/brain.rs BRAIN_FORMAT_VERSION)"
  echo "replay format:  $(const crates/ekit-core/src/replay.rs REPLAY_FORMAT_VERSION)"
  echo "decision math:  $(const crates/ekit-core/src/dmath.rs DECISION_MATH_VERSION)"
  case "$target" in
    *-cpu) echo "build:          CPU-only (cargo build --locked --release -p ekit-ffi --no-default-features --features alloc-hooks)" ;;
    *) echo "build:          full (GPU engine + ekt-host helper; cargo build --locked --release -p ekit-ffi -p ekit-remote --features ekit-ffi/gpu,ekit-ffi/remote)" ;;
  esac
  echo
  echo "files (SHA-256):"
  dirs=(lib)
  if [ -d "$d/bin" ]; then dirs+=(bin); fi
  (cd "$d" && find "${dirs[@]}" -type f | LC_ALL=C sort | while read -r f; do
    if command -v sha256sum >/dev/null; then sha256sum "$f"; else shasum -a 256 "$f"; fi
  done)
} > "$d/BUILD-INFO.txt"
# The same provenance beside the archive, readable without unpacking it.
cp "$d/BUILD-INFO.txt" "$outdir/$name.BUILD-INFO.txt"

case "$target" in
  windows-*) archive="$outdir/$name.zip" ;;
  *) archive="$outdir/$name.tar.gz" ;;
esac
rm -f "$archive"
py "$root/scripts/make-archive.py" "$archive" "$stage" "$name"
echo "$archive"
