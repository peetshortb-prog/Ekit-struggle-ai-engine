#!/usr/bin/env python3
"""The build and run lines each example of a release archive prints.

    scripts/archive-examples.py ROOT

ROOT is the archive's top folder. Every examples/c/*.c and
examples/cpp/*.cpp must hold, in its first comment, a block that starts
with a line containing "From the release archive" and is followed by
indented command lines (" *   ..."; a line ending in a backslash goes on
on the next one): the first command builds the example, the others run
it, from ROOT. Prints one tab-separated line per example:

    FILE <TAB> BUILD <TAB> RUN1 <TAB> RUN2 ...

and exits 1 naming any example without such a block (scripts/check-archive.sh
builds and runs each line, so a shipped example's documented commands are
the ones tested). examples/c/first_decision.c is the quickstart's program:
docs/quickstart.md gives its commands, and check-archive.sh runs those.
"""
import glob
import os
import sys


def commands(path):
    with open(path, encoding="utf-8") as f:
        head = f.read().split("*/", 1)[0].split("\n")
    for i, line in enumerate(head):
        if "From the release archive" in line:
            break
    else:
        return None
    cmds, cur = [], ""
    for line in head[i + 1:]:
        body = line.lstrip()
        if not body.startswith("*   ") and not cur:
            if cmds:
                break
            continue
        text = body[1:].strip()
        if text.endswith("\\"):
            cur += text[:-1].strip() + " "
            continue
        cmds.append((cur + text).strip())
        cur = ""
    return cmds or None


def main():
    sys.stdout.reconfigure(newline="\n")
    root = sys.argv[1]
    files = sorted(glob.glob(os.path.join(root, "examples", "c", "*.c")))
    files += sorted(glob.glob(os.path.join(root, "examples", "cpp", "*.cpp")))
    bad = 0
    for f in files:
        rel = os.path.relpath(f, root).replace(os.sep, "/")
        if rel == "examples/c/first_decision.c":
            continue
        cmds = commands(f)
        if not cmds:
            print(f"{rel}: no 'From the release archive' build and run lines", file=sys.stderr)
            bad += 1
            continue
        print("\t".join([rel] + cmds))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
