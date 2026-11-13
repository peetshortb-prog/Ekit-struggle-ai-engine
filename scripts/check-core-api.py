#!/usr/bin/env python3
"""1.0 core API gate: ekt_core.h declares exactly the allowlisted functions.

    scripts/check-core-api.py [--header crates/ekit-ffi/include/ekt_core.h]
                              [--list docs/api-1.0-core.txt]

The 1.0 core (docs/api-1.0.md) is the part of the C API covered by the ABI
freeze, and it must stay small. This check lists the functions ekt_core.h
declares and fails when

  * a function is declared that the allowlist does not name (it appeared
    without a decision), or the allowlist names one the header does not
    declare (it disappeared without one);
  * the allowlist's functions plus its `reserved NAME` slots (planned core
    functions that do not exist yet) are more than 40.

Fix either by regenerating the header from ekt.h (see
crates/ekit-ffi/tests/core_header.rs) or by changing the allowlist and
docs/api-1.0.md in the same pull request. Needs only Python 3, no build.
Exits 0 when the core matches, 1 when not, 2 on usage errors.
"""

import argparse
import os
import re
import sys

CAP = 40
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def header_functions(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    # A declaration: a return type, then `ekt_name(` at the top level.
    return sorted(set(re.findall(r"\b(ekt_\w+)\s*\(", text)))


def allowlist(path):
    functions, reserved = [], []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            words = line.split()
            if len(words) == 2 and words[0] == "reserved":
                reserved.append(words[1])
            elif len(words) == 1 and re.fullmatch(r"ekt_\w+", words[0]):
                functions.append(words[0])
            else:
                print(f"{path}:{n}: not a function name or `reserved NAME`: {line}")
                sys.exit(2)
    dupes = sorted({f for f in functions if functions.count(f) > 1})
    if dupes:
        print(f"{path}: listed twice: {', '.join(dupes)}")
        sys.exit(2)
    return functions, reserved


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--header", default=os.path.join(ROOT, "crates/ekit-ffi/include/ekt_core.h"))
    ap.add_argument("--list", default=os.path.join(ROOT, "docs/api-1.0-core.txt"))
    args = ap.parse_args()

    declared = header_functions(args.header)
    listed, reserved = allowlist(args.list)

    print(f"ekt_core.h declares {len(declared)} functions:")
    for name in declared:
        print(f"  {name}")
    for name in reserved:
        print(f"  {name}  (reserved slot)")
    slots = len(listed) + len(reserved)
    print(f"{len(listed)} listed + {len(reserved)} reserved = {slots} of {CAP}")

    ok = True
    added = sorted(set(declared) - set(listed))
    removed = sorted(set(listed) - set(declared))
    if added:
        ok = False
        print(f"error: in ekt_core.h but not in {os.path.relpath(args.list, ROOT)}: {', '.join(added)}")
    if removed:
        ok = False
        print(f"error: in {os.path.relpath(args.list, ROOT)} but not in ekt_core.h: {', '.join(removed)}")
    clash = sorted(set(reserved) & set(declared))
    if clash:
        ok = False
        print(f"error: reserved but already declared (list them as functions): {', '.join(clash)}")
    if slots > CAP:
        ok = False
        print(f"error: the 1.0 core is capped at {CAP} functions (reserved slots included); it has {slots}")
    if not ok:
        print("A core function appears, disappears or goes over the cap only with a decision:")
        print("update docs/api-1.0-core.txt and docs/api-1.0.md, then regenerate the headers with")
        print("EKT_WRITE_CORE_HEADER=1 cargo test -p ekit-ffi --no-default-features --test core_header")
        return 1
    print("ok: the 1.0 core matches its allowlist")
    return 0


if __name__ == "__main__":
    sys.exit(main())
