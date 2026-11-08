#!/usr/bin/env bash
# Print one section of CHANGELOG.md, heading included: the release notes of a
# version, or the `Unreleased` section.
#
#   scripts/changelog-excerpt.sh 0.1.0
#   scripts/changelog-excerpt.sh Unreleased
#
# The section runs from its `## ` heading to the next `## ` heading. Exits 1
# (and prints nothing) when there is no such section.
set -euo pipefail

cd "$(dirname "$0")/.."

want="${1:?usage: changelog-excerpt.sh VERSION|Unreleased}"
want="${want#v}"

awk -v want="$want" '
  function key(h) {
    sub(/^## +/, "", h)
    sub(/^\[/, "", h)
    sub(/^v/, "", h)
    split(h, parts, /[] \t(]/)
    return parts[1]
  }
  /^## / {
    if (printing) exit
    if (tolower(key($0)) == tolower(want)) { printing = 1; found = 1 }
  }
  printing { print }
  END { exit found ? 0 : 1 }
' CHANGELOG.md
