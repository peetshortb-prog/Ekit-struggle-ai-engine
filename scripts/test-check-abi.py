#!/usr/bin/env python3
"""Self-test for scripts/check-abi.py on tiny fixture headers.

    scripts/test-check-abi.py [--cc CC]

Each case writes an old and a new header to a temporary directory, runs
check-abi.py on them with CC (default: $CC, else cc) and checks the exit code
and a line of the output. The fixtures copy the shape of ekt.h that broke the
check once: a struct (and an enum) defined twice under preprocessor
conditions, of which the compiler sees one. EKT_TEST_INACTIVE is never
defined, so the same definition is active on every host.

Exits 0 when every case passes, 1 otherwise.
"""

import argparse
import os
import subprocess
import sys
import tempfile

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check-abi.py")

# The active definition comes first and the inactive one last, as in ekt.h
# (64-bit EktThinkArgs, then the EKT_POINTER_32 one): a parser that lets the
# last definition win reads the wrong one.
BASE = """\
#ifndef FIX_H
#define FIX_H
#include <stdint.h>
#define EKT_ABI_VERSION 1
#define EKT_LIMIT 4

typedef enum EktMode {{
  EKT_MODE_A = 0,
  EKT_MODE_B = 1,
}} EktMode;

#if !defined(EKT_TEST_INACTIVE)
typedef enum EktWidth {{
  EKT_WIDTH_WIDE = 0,
  EKT_WIDTH_NARROW = 1,
}} EktWidth;
#endif
#if defined(EKT_TEST_INACTIVE)
typedef enum EktWidth {{
  EKT_WIDTH_WIDE = 0,
  EKT_WIDTH_NARROW = 1,
}} EktWidth;
#endif

#if !defined(EKT_TEST_INACTIVE)
typedef struct EktArgs {{
{active}
}} EktArgs;
#endif

#if defined(EKT_TEST_INACTIVE)
typedef struct EktArgs {{
{inactive}
}} EktArgs;
#endif

uint32_t ekt_args_size(const struct EktArgs *args);
{extra}
#endif
"""

ACTIVE = """\
  uint32_t struct_size;
  uint32_t flags;
  uint32_t *out_status;
  uint64_t reserved[2];"""

INACTIVE = """\
  uint32_t struct_size;
  uint32_t flags;
  uint32_t *out_status;
  uint32_t out_status_pad;
  uint64_t reserved[2];"""


def header(active=ACTIVE, inactive=INACTIVE, extra=""):
    return BASE.format(active=active, inactive=inactive, extra=extra)


# name, old header, new header, expected exit code, text the output must contain
CASES = [
    (
        "conditional struct and enum pairs compare clean against themselves",
        header(),
        header(),
        0,
        "ok: the new header is ABI-compatible",
    ),
    (
        "a field moved in the active definition is caught",
        header(),
        header(active=ACTIVE.replace("  uint32_t struct_size;\n  uint32_t flags;", "  uint32_t flags;\n  uint32_t struct_size;")),
        1,
        "field flags moved from offset 4 to 0",
    ),
    (
        "a field only the inactive definition has is ignored",
        header(inactive=INACTIVE.replace("  uint64_t reserved[2];", "  uint32_t only_inactive;\n  uint64_t reserved[2];")),
        header(),
        0,
        "ok: the new header is ABI-compatible",
    ),
    (
        "a duplicate enumerator value fails",
        header(),
        header().replace("EKT_MODE_B = 1", "EKT_MODE_B = 0"),
        1,
        "duplicate enumerator value: EKT_MODE_A and EKT_MODE_B are both 0 in EktMode",
    ),
    (
        "a duplicate enumerator value is reported for a new header that does not compile",
        header(),
        header(extra="this does not compile;").replace("EKT_MODE_B = 1", "EKT_MODE_B = 0"),
        1,
        "duplicate enumerator value: EKT_MODE_A and EKT_MODE_B are both 0 in EktMode",
    ),
    (
        "a new header that does not compile fails",
        header(),
        header(extra="this does not compile;"),
        1,
        "the NEW header does not compile",
    ),
    (
        "a new header whose preprocessing fails does not compile",
        header(),
        header(extra="#include \"no-such-header.h\""),
        1,
        "the NEW header does not compile",
    ),
    (
        "an old header that does not compile: nothing compared",
        header(extra="this does not compile;"),
        header(),
        3,
        "the OLD header does not compile",
    ),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"))
    a = ap.parse_args()

    failed = 0
    with tempfile.TemporaryDirectory() as d:
        for i, (name, old, new, want_code, want_text) in enumerate(CASES):
            paths = []
            for which, text in (("old", old), ("new", new)):
                p = os.path.join(d, f"{i}-{which}.h")
                with open(p, "w", encoding="utf-8") as f:
                    f.write(text)
                paths.append(p)
            r = subprocess.run(
                [sys.executable, SCRIPT, *paths, "--cc", a.cc], capture_output=True, text=True
            )
            out = r.stdout + r.stderr
            if r.returncode == want_code and want_text in out:
                print(f"ok    {name}")
            else:
                failed += 1
                print(f"FAIL  {name}: exit {r.returncode} (want {want_code}), want output containing {want_text!r}")
                print("      " + out.strip().replace("\n", "\n      "))
    print(f"{len(CASES) - failed}/{len(CASES)} cases pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
