#!/usr/bin/env bash
# The README path, literally: follow docs/quickstart.md (the README's "New
# here?" link) in a fresh clone, running the guide's own commands as printed
# and comparing the program's output with the guide's, byte for byte.
#
#   scripts/readme-path.sh [DIR]
#
# DIR is a fresh clone (default: clone this checkout's HEAD into a new
# folder under TMPDIR first). Linux or macOS with only what the quickstart
# asks for: Rust 1.88 or later, a C compiler, the clone. CI runs it in the
# rust:1.88-slim container (.github/workflows/readme-path.yml). Steps:
#   0. the relative links of README.md and docs/quickstart.md point at files
#      that exist; the stated prerequisites are present
#   1. the build command of step 1 (```sh block 1)
#   2. the ```c program saved as first_decision.c; the Linux link command
#   3. ./first_decision, output = the guide's first ```text block
#   4. the step-4 commands (copy, sed, run) = the second ```text block; the
#      misspelling = the third
#   5. the "Where next" core_smoke command, ending with a line "ok: "
# Fails at the first command that fails or output that differs.
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
if [ "$#" -ge 1 ]; then
  dir="$(cd "$1" && pwd)"
else
  dir="$(mktemp -d)/fresh"
  git clone --quiet --no-local "$here" "$dir"
fi
cd "$dir"
doc=docs/quickstart.md
block() { scripts/doc-block.sh "$@"; }
fail() { echo "::error::README path: $*" >&2; exit 1; }
step() { echo; echo "=== $* ($(($(date +%s) - t0)) s)"; }
t0=$(date +%s)

step "0. links and prerequisites"
for page in README.md "$doc"; do
  base=$(dirname "$page")
  # [text](target) links that are not web links or bare anchors.
  grep -o '](\([^)#: ]*\)\(#[^)]*\)\{0,1\})' "$page" | sed 's/^](//; s/)$//; s/#.*//' | sort -u |
    while read -r target; do
      [ -n "$target" ] || continue
      [ -e "$base/$target" ] || fail "$page links to $target, which does not exist"
    done
done
command -v cargo >/dev/null || fail "no cargo (the quickstart asks for Rust 1.88 or later)"
command -v cc >/dev/null || fail "no cc (the quickstart asks for a C compiler)"
rustc --version
cc --version | head -n 1
grep -q 'Rust 1.88 or later' "$doc" || fail "the quickstart no longer states Rust 1.88 (update this script and the CI container)"

step "1. build the library"
cmd=$(block "$doc" sh 1)
echo "$cmd"
case "$cmd" in *"cargo build -p ekit-ffi --release"*) ;; *) fail "step 1 is not the cargo build" ;; esac
sh -e -c "$cmd"
[ -f target/release/libekt.a ] || fail "no target/release/libekt.a after step 1"

step "2. compile the first program"
block "$doc" c 1 > first_decision.c
echo "first_decision.c: $(wc -l < first_decision.c) lines"
grep -Eq "compile an? $(wc -l < first_decision.c | tr -d ' ')-line C program" "$doc" || fail "the stated line count is wrong"
cmd=$(block "$doc" sh -m "first_decision.c target/release/libekt.a")
echo "$cmd"
sh -e -c "$cmd"

step "3. run it"
i=1
while cmd=$(block "$doc" sh "$i"); do
  if [ "$cmd" = "./first_decision" ]; then break; fi
  i=$((i + 1))
done
[ "$cmd" = "./first_decision" ] || fail "no \`./first_decision\` block in step 3"
sh -e -c "$cmd" > out1.txt
cat out1.txt
diff -u <(block "$doc" text 1) out1.txt || fail "step 3 printed something else than the guide"

step "4. change one weight"
cmd=$(block "$doc" sh -m "my_soldier.brain")
echo "$cmd"
sh -e -c "$cmd" > out2.txt
cat out2.txt
diff -u <(block "$doc" text 2) out2.txt || fail "step 4 printed something else than the guide"
# "misspell the feature (feature threat_lvl 5.0) and run again"
grep -q 'feature threat_lvl 5.0' "$doc" || fail "the misspelling text changed (update this script)"
sed 's/^  feature threat_level 5.0$/  feature threat_lvl 5.0/' my_soldier.brain > bad.brain
mv bad.brain my_soldier.brain
if ./first_decision my_soldier.brain 2> out3.txt; then fail "the misspelt brain loaded"; fi
cat out3.txt
diff -u <(block "$doc" text 3) out3.txt || fail "the misspelling's error is not the guide's"

step "5. the 1.0 core end to end (Where next)"
cmd=$(block "$doc" sh -m "core_smoke.c")
echo "$cmd"
sh -e -c "$cmd" > out4.txt
tail -n 3 out4.txt
tail -n 1 out4.txt | grep -q '^ok: ' || fail "core_smoke did not end with a line starting ok:"

step "README path passed"
