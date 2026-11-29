#!/usr/bin/env bash
# Install check of one release archive: what a customer gets, not the
# repository. Unpacks it into an empty folder, checks its files, the
# SHA-256 lines of its BUILD-INFO.txt and that every relative link of every
# markdown file in it resolves inside it (scripts/package-links.py), then
# compiles and runs, against only the archive's include/ and lib/:
#   examples/c/first_decision.c  the quickstart's program: its output must
#                                be the quickstart's, before and after the
#                                one-weight edit, and for the misspelling
#   every other examples/c/*.c and examples/cpp/*.cpp
#                                with the build and run lines its first
#                                comment prints under "From the release
#                                archive" (scripts/archive-examples.py),
#                                from the archive's top folder; each must
#                                exit 0 (core_smoke must end with "ok: ",
#                                the C++ lockstep sample must find the
#                                injected bit at tick 120)
#
#   scripts/check-archive.sh ARCHIVE      (.tar.gz or .zip)
#
# Compilers: CC and CXX (default cc and c++; on Windows gcc and g++ from
# MinGW-w64, linking the DLL's import library as docs/quickstart.md says).
# Linux and macOS link the static library, then the shared one. Called by
# scripts/build-release.sh; TMPDIR is where it unpacks.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
archive=${1:?usage: check-archive.sh ARCHIVE}
archive="$(cd "$(dirname "$archive")" && pwd)/$(basename "$archive")"

py() {
  local p
  for p in "${PYTHON:-}" python3 python; do
    if [ -n "$p" ] && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 8))' >/dev/null 2>&1; then
      "$p" "$@"
      return
    fi
  done
  echo "check-archive.sh needs Python 3.8 or later (set PYTHON)" >&2
  return 1
}
fail() { echo "::error::check-archive: $*" >&2; exit 1; }
say() { echo "--> $*"; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
case "$archive" in
  *.tar.gz) tar -xzf "$archive" -C "$work" ;;
  *.zip) py -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$archive" "$work" ;;
  *) fail "$archive is not .tar.gz or .zip" ;;
esac
top=$(ls "$work")
[ "$(echo "$top" | wc -l)" -eq 1 ] || fail "the archive must hold one top folder, not: $top"
cd "$work/$top"
say "unpacked $(basename "$archive") into an empty folder: $top/"

for f in include/ekt.h include/ekt_core.h include/ekt_experimental.h \
         LICENSE-MIT LICENSE-APACHE NOTICE README.md CHANGELOG.md BUILD-INFO.txt \
         docs/quickstart.md examples/c/first_decision.c examples/c/core_smoke.c \
         examples/cpp/lockstep.cpp examples/sample_role.brain examples/sample_role.adapter \
         MEASUREMENTS.md spec/README.md spec/replay-v13.md golden/digests.txt \
         THIRD-PARTY-LICENSES.txt; do
  [ -f "$f" ] || fail "missing $f"
done
grep -q '^signing: ' BUILD-INFO.txt || fail "BUILD-INFO.txt does not say how it is signed"
# The SHA-256 lines of BUILD-INFO.txt describe the libraries packed.
sed -n '/^files (SHA-256):$/,$p' BUILD-INFO.txt | sed 1d > "$work/libsums"
[ -s "$work/libsums" ] || fail "BUILD-INFO.txt lists no library"
sha256sum -c --quiet "$work/libsums" || fail "a library does not match BUILD-INFO.txt"
say "files present; libraries match BUILD-INFO.txt"
links=$(py "$root/scripts/package-links.py" check .) || { echo "$links"; fail "dead links in the archive's markdown"; }
say "links: $links"
py "$root/scripts/archive-examples.py" . > "$work/examples.tsv" || fail "an example prints no build and run lines for the archive"

doc=docs/quickstart.md
block() { "$root/scripts/doc-block.sh" "$@"; }
mkdir -p target
exe=
if [ -f lib/ekt.dll ]; then
  # Windows: the DLL beside the programs, linked through its import library.
  CC=${CC:-gcc} CXX=${CXX:-g++}
  libs=(lib/ekt.dll.lib) sys=() exe=.exe
  cp lib/ekt.dll . && cp lib/ekt.dll target/
  kinds=(dll)
else
  CC=${CC:-cc} CXX=${CXX:-c++}
  # The system libraries BUILD-INFO.txt names, as a customer would use them.
  read -r -a sys <<< "$(sed -n 's/^static link: *lib\/libekt\.a //p' BUILD-INFO.txt)"
  case "${sys[*]}" in
    "" | "(system"*) case "$(uname -s)" in
           Darwin) sys=(-lpthread -lm) ;;
           *) sys=(-lpthread -ldl -lm) ;;
         esac ;;
  esac
  kinds=(static)
  if [ -f lib/libekt.so ] || [ -f lib/libekt.dylib ]; then kinds+=(shared); fi
fi

for kind in "${kinds[@]}"; do
  case "$kind" in
    static) libs=(lib/libekt.a) ;;
    shared) libs=(-L lib -lekt) ;;
    dll) ;;
  esac
  run() { LD_LIBRARY_PATH=lib DYLD_LIBRARY_PATH=lib "$@"; }
  say "$kind library: $CC $("$CC" -dumpversion 2>/dev/null || true), $CXX"

  "$CC" -std=c99 -Wall -Wextra -Werror -I include examples/c/first_decision.c \
    "${libs[@]}" "${sys[@]}" -o "first_decision$exe"
  run "./first_decision$exe" | tr -d '\r' > target/out1.txt
  diff -u <(block "$doc" text 1) target/out1.txt || fail "first_decision: not the quickstart's output"
  # Step 4 of the quickstart: one weight changed (portable sed, no -i).
  sed 's/^  feature threat_level 1.5$/  feature threat_level 5.0/' examples/sample_role.brain > my_soldier.brain
  run "./first_decision$exe" my_soldier.brain | tr -d '\r' > target/out2.txt
  diff -u <(block "$doc" text 2) target/out2.txt || fail "first_decision my_soldier.brain: not the quickstart's output"
  sed 's/^  feature threat_level 5.0$/  feature threat_lvl 5.0/' my_soldier.brain > target/bad.brain
  if run "./first_decision$exe" target/bad.brain 2> target/err.raw; then
    fail "a misspelt feature loaded"
  fi
  tr -d '\r' < target/err.raw > target/err.txt
  diff -u <(block "$doc" text 3) target/err.txt || fail "the misspelling's error is not the quickstart's"
  say "quickstart program: the quickstart's three outputs, exactly"

  # Every other example, with the lines it prints for the archive: the
  # compiler and the library this platform and kind link.
  n=0
  while IFS= read -r line; do
    line=${line%$'\r'}
    IFS=$'\t' read -r -a cmd <<< "$line"
    file=${cmd[0]} build=${cmd[1]}
    case "$build" in
      "cc "*) build="$CC ${build#cc }" ;;
      "c++ "*) build="$CXX ${build#c++ }" ;;
      *) fail "$file: the build line does not start with cc or c++: $build" ;;
    esac
    build=${build//"lib/libekt.a -lpthread -ldl -lm"/"${libs[*]} ${sys[*]}"}
    ( eval "$build" ) > "$work/build.log" 2>&1 || { cat "$work/build.log"; fail "$file: does not build: $build"; }
    for r in "${cmd[@]:2}"; do
      if ! ( run bash -c "$r" ) > "$work/run.log" 2>&1; then
        tail -n 20 "$work/run.log"
        fail "$file: '$r' failed"
      fi
      tr -d '\r' < "$work/run.log" > "$work/run.txt"
      case "$file:$r" in
        examples/c/core_smoke.c:*) tail -n 1 "$work/run.txt" | grep -q '^ok: ' || fail "core_smoke did not end with ok:" ;;
        "examples/cpp/lockstep.cpp:./lockstep --inject 120")
          grep -q '^ok: .* found at tick 120$' "$work/run.txt" || { cat "$work/run.txt"; fail "lockstep --inject 120"; } ;;
        examples/cpp/lockstep.cpp:*) grep -q '^ok: lockstep' "$work/run.txt" || { cat "$work/run.txt"; fail "lockstep clean run"; } ;;
      esac
    done
    n=$((n + 1))
  done < "$work/examples.tsv"
  say "$kind library: $n examples built and run with their own archive lines (and the quickstart program)"
done
say "install check passed: $(basename "$archive")"
