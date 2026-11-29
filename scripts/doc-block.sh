#!/usr/bin/env bash
# Print one fenced code block of a Markdown guide, without its fences and
# with the fence's indentation removed (blocks inside list items).
#
#   scripts/doc-block.sh FILE LANG N          the Nth ```LANG block (1 = first)
#   scripts/doc-block.sh FILE LANG -m TEXT    the first ```LANG block containing TEXT
#
# Exits 1 (and prints nothing) when there is no such block. Used to run a
# guide's commands and compare its printed output literally
# (scripts/readme-path.sh) and to ship the quickstart's program
# (scripts/package-release.sh), so the guide cannot drift from what runs.
set -euo pipefail

file=${1:?usage: doc-block.sh FILE LANG N|-m TEXT}
lang=${2:?usage: doc-block.sh FILE LANG N|-m TEXT}
shift 2
if [ "${1:-}" = "-m" ]; then
  n=0 match=${2:?-m needs a text}
else
  n=${1:?usage: doc-block.sh FILE LANG N|-m TEXT} match=
fi

tr -d '\r' < "$file" | awk -v lang="$lang" -v want="$n" -v needle="$match" '
  function flush() {
    if (!found && ((want > 0 && count == want) || (want == 0 && index(body, needle) > 0))) {
      printf "%s", body
      found = 1
    }
  }
  !inblock && match($0, /^[ \t]*```/) {
    indent = RLENGTH - 3
    info = substr($0, RLENGTH + 1)
    sub(/[ \t]+$/, "", info)
    inblock = 1
    mine = (info == lang)
    if (mine) { count++; body = "" }
    next
  }
  inblock && $0 ~ /^[ \t]*```[ \t]*$/ {
    if (mine) flush()
    inblock = 0
    next
  }
  inblock && mine {
    line = $0
    if (substr(line, 1, indent) ~ /^[ \t]*$/) line = substr(line, indent + 1)
    body = body line "\n"
  }
  END { exit found ? 0 : 1 }
'
