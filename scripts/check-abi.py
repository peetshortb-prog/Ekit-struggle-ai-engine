#!/usr/bin/env python3
"""C ABI check: does a new ekt.h break a program built against an old one?

    scripts/check-abi.py OLD_HEADER NEW_HEADER [--cc CC]

Compares the two headers and fails on any change a compiled game would feel,
unless EKT_ABI_VERSION went up (then the differences are listed and the check
passes: a deliberate break is announced by the ABI number; see
docs/releasing.md). Checked:

  * every function in the old header is still declared, with the same
    return type and parameter types (parameter names may change; an
    `EKT_DEPRECATED("...")` marker is not part of the ABI);
  * every `#define EKT_*` keeps its value (EKT_ABI_VERSION aside);
  * every enumerator keeps its value;
  * every struct with a body keeps its size and alignment, and every field
    that keeps its name keeps its offset (a reserved field may be renamed:
    that is how the frozen ABI grows). The sizes and offsets come from
    compiling a small C program against each header with CC (default: cc),
    so they are the host compiler's real layout. Structs and enums are read
    from the header preprocessed by CC (`cc -E -P`), so of a type defined
    under preprocessor conditions (EktThinkArgs: one definition for 64-bit
    pointers, one for EKT_POINTER_32) the definition CC sees is checked.

Additions (new functions, structs, constants, enumerators) are fine: that is
a minor release.

Two things fail whatever EKT_ABI_VERSION says, because they are faults of the
new header alone:

  * two enumerators of one enum with the same value (read from the text,
    before anything is compiled, so it is reported for a header that does
    not compile too);
  * a new header that does not compile.

The new header is compiled first. If it compiles and the old one does not,
nothing is compared (a header that does not compile has no layout to compare
with) and the exit code says so, for a caller that has another reference to
check against.

Exit codes:
  0  compatible
  1  not compatible, a duplicate enumerator value, or the new header does
     not compile
  2  usage error
  3  the old header does not compile (and the new header has no fault of its
     own): no comparison was made
"""

import argparse
import atexit
import os
import re
import shutil
import subprocess
import sys
import tempfile


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def norm(s):
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s*([(),*\[\]])\s*", r"\1", s)
    return s


def param_types(params):
    """Drop parameter names: `const struct EktBrain *brain` -> `const struct EktBrain*`."""
    out = []
    for p in params.split(","):
        p = norm(p)
        if p in ("void", ""):
            out.append(p)
            continue
        # Array parameters keep their brackets but lose the name.
        p = re.sub(r"\b\w+(\[[^\]]*\])$", r"\1", p)
        # A trailing identifier after the type is the name.
        m = re.match(r"^(.*?[\s*])(\w+)$", p)
        if m and not re.fullmatch(r"(const|unsigned|signed|struct|enum)", m.group(2)):
            head = m.group(1).strip()
            if head and head not in ("const", "struct", "enum", "unsigned", "signed"):
                p = head
        out.append(norm(p))
    return ",".join(out)


class DoesNotCompile(Exception):
    """The compiler rejected a header; the message is the compiler's stderr."""


def preprocess(header, cc):
    """The header as the compiler sees it: `cc -E -P` with the probe's flags.

    Of a type defined under preprocessor conditions (EktThinkArgs has one
    definition for 64-bit and one for 32-bit pointers) only the definition
    that is active for this compiler is left. Raises DoesNotCompile when
    preprocessing fails."""
    with open(header, encoding="utf-8") as f:
        header_text = f.read()
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "header.h"), "w", encoding="utf-8") as f:
            f.write(header_text)
        src = os.path.join(d, "pp.c")
        with open(src, "w", encoding="utf-8") as f:
            f.write('#include "header.h"\n')
        r = subprocess.run([cc, "-std=c11", "-w", "-E", "-P", src], capture_output=True, text=True)
    if r.returncode != 0:
        raise DoesNotCompile(r.stderr.strip())
    return r.stdout


def parse(path, cc):
    """Read a header. Struct fields and enumerators come from the
    preprocessed header (the active definitions only); `#define EKT_*`
    values and function declarations from its text. If preprocessing fails,
    enumerators come from the text, so a duplicate value is still reported,
    and `pp_error` says why (the header does not compile)."""
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    text = strip_comments(raw)

    defines = {}
    for m in re.finditer(r"^\s*#define\s+(EKT_\w+)\s+(.+?)\s*$", text, flags=re.M):
        defines[m.group(1)] = norm(m.group(2))

    body = re.sub(r"^\s*#.*$", " ", text, flags=re.M)

    # Types are taken from the preprocessed header, which also holds what the
    # system headers define: keep only the types this header defines.
    own_enums = set(re.findall(r"typedef\s+enum\s+(\w+)\s*\{", body))
    own_structs = set(re.findall(r"typedef\s+struct\s+(\w+)\s*\{", body))
    try:
        types, pp_error = preprocess(path, cc), None
    except DoesNotCompile as e:
        types, pp_error = body, str(e)

    enums = {}
    enum_members = {}
    for m in re.finditer(r"typedef\s+enum\s+(\w+)\s*\{(.*?)\}\s*\w+\s*;", types, flags=re.S):
        if m.group(1) not in own_enums:
            continue
        nxt = 0
        members = enum_members.setdefault(m.group(1), [])
        for item in m.group(2).split(","):
            item = item.strip()
            if not item:
                continue
            if "=" in item:
                name, val = (x.strip() for x in item.split("=", 1))
                nxt = int(val.rstrip("uUlL"), 0)
            else:
                name = item
            enums[name] = nxt
            members.append((name, nxt))
            nxt += 1

    structs = {}
    for m in re.finditer(r"typedef\s+struct\s+(\w+)\s*\{(.*?)\}\s*\w+\s*;", types, flags=re.S):
        if m.group(1) not in own_structs:
            continue
        fields = {}
        for decl in m.group(2).split(";"):
            decl = norm(decl)
            if not decl:
                continue
            fm = re.search(r"(\w+)((\[[^\]]*\])*)$", decl)
            if fm:
                # The field's type: the declaration with its name taken out.
                fields[fm.group(1)] = norm(decl[: fm.start(1)] + fm.group(2))
        structs[m.group(1)] = fields

    # Function declarations: whatever ends in `ekt_name(...);` at top level.
    flat = re.sub(r"typedef\s+(enum|struct)\s+\w+\s*\{.*?\}\s*\w+\s*;", " ", body, flags=re.S)
    flat = re.sub(r"typedef\s+struct\s+\w+\s+\w+\s*;", " ", flat)
    funcs = {}
    for decl in flat.split(";"):
        # `EKT_DEPRECATED("...")` only adds a compiler warning: not ABI.
        decl = norm(re.sub(r'\bEKT_DEPRECATED\("(?:[^"\\]|\\.)*"\)', " ", decl))
        fm = re.match(r"^(.*?)\b(ekt_\w+)\((.*)\)$", decl)
        if not fm:
            continue
        ret = norm(fm.group(1))
        funcs[fm.group(2)] = f"{ret} {fm.group(2)}({param_types(fm.group(3))})"
    abi = defines.get("EKT_ABI_VERSION")
    return {
        "defines": defines,
        "enums": enums,
        "enum_members": enum_members,
        "structs": structs,
        "funcs": funcs,
        "abi": int(abi.rstrip("uU")) if abi else None,
        "pp_error": pp_error,
    }


def duplicate_values(enum_members):
    """Enumerators that share a value with an earlier one of the same enum."""
    out = []
    for enum, members in enum_members.items():
        first = {}
        for name, val in members:
            if val in first:
                out.append(f"duplicate enumerator value: {first[val]} and {name} are both {val} in {enum}")
            else:
                first[val] = name
    return out


def layout(header, structs, cc):
    """Compile a probe against `header`; return {struct: (size, align, {field: offset})}.

    Raises DoesNotCompile when the compiler rejects the header."""
    with open(header, encoding="utf-8") as f:
        header_text = f.read()
    lines = [
        "#include <stddef.h>",
        "#include <stdio.h>",
        '#include "header.h"',
        "int main(void) {",
    ]
    for s, fields in structs.items():
        lines.append(f'  printf("S {s} %zu %zu\\n", sizeof(struct {s}), _Alignof(struct {s}));')
        for fld in fields:
            lines.append(f'  printf("O {s} {fld} %zu\\n", offsetof(struct {s}, {fld}));')
    lines += ["  return 0;", "}"]
    with tempfile.TemporaryDirectory() as d:
        # A copy beside the probe: the header may be a pipe (<(git show ...)).
        with open(os.path.join(d, "header.h"), "w", encoding="utf-8") as f:
            f.write(header_text)
        src = os.path.join(d, "probe.c")
        exe = os.path.join(d, "probe")
        with open(src, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        built = subprocess.run([cc, "-std=c11", "-w", src, "-o", exe], capture_output=True, text=True)
        if built.returncode != 0:
            raise DoesNotCompile(built.stderr.strip())
        out = subprocess.run([exe], check=True, capture_output=True, text=True).stdout
    res = {}
    for line in out.splitlines():
        parts = line.split()
        if parts[0] == "S":
            res[parts[1]] = [int(parts[2]), int(parts[3]), {}]
        else:
            res[parts[1]][2][parts[2]] = int(parts[3])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"))
    a = ap.parse_args()

    # Read each header once (either may be a pipe, e.g. <(git show ...)) and
    # work on copies from then on.
    tmp = tempfile.mkdtemp()
    atexit.register(shutil.rmtree, tmp, True)
    shown = {"old": a.old, "new": a.new}
    for which in ("old", "new"):
        with open(getattr(a, which), encoding="utf-8") as f:
            text = f.read()
        copy = os.path.join(tmp, f"{which}.h")
        with open(copy, "w", encoding="utf-8") as f:
            f.write(text)
        setattr(a, which, copy)

    old, new = parse(a.old, a.cc), parse(a.new, a.cc)
    breaks, adds = [], []

    duplicates = duplicate_values(new["enum_members"])
    for x in duplicates:
        print("::error title=C ABI break::" + x)

    shared = {s: f for s, f in old["structs"].items() if s in new["structs"]}
    try:
        if new["pp_error"] is not None:
            raise DoesNotCompile(new["pp_error"])
        ln = layout(a.new, {s: [f for f in shared[s] if f in new["structs"][s]] for s in shared}, a.cc)
    except DoesNotCompile as e:
        print(f"the NEW header does not compile ({shown['new']}):")
        print(e)
        return 1
    try:
        if old["pp_error"] is not None:
            raise DoesNotCompile(old["pp_error"])
        lo = layout(a.old, shared, a.cc)
    except DoesNotCompile as e:
        if duplicates:
            return 1
        print(f"the OLD header does not compile ({shown['old']}):")
        print(e)
        return 3

    for name, proto in sorted(old["funcs"].items()):
        if name not in new["funcs"]:
            breaks.append(f"function removed: {proto}")
        elif new["funcs"][name] != proto:
            breaks.append(f"function changed:\n    was: {proto}\n    now: {new['funcs'][name]}")
    adds += [f"function added: {n}" for n in sorted(set(new["funcs"]) - set(old["funcs"]))]

    for name, val in sorted(old["defines"].items()):
        if name in ("EKT_ABI_VERSION", "EKT_H", "EKT_CORE_H"):
            continue
        if name not in new["defines"]:
            breaks.append(f"constant removed: {name}")
        elif new["defines"][name] != val:
            breaks.append(f"constant changed: {name} {val} -> {new['defines'][name]}")
    adds += [f"constant added: {n}" for n in sorted(set(new["defines"]) - set(old["defines"]))]

    for name, val in sorted(old["enums"].items()):
        if name not in new["enums"]:
            breaks.append(f"enumerator removed: {name}")
        elif new["enums"][name] != val:
            breaks.append(f"enumerator changed: {name} {val} -> {new['enums'][name]}")
    adds += [f"enumerator added: {n}" for n in sorted(set(new["enums"]) - set(old["enums"]))]

    for s in sorted(set(old["structs"]) - set(new["structs"])):
        breaks.append(f"struct removed: {s}")
    adds += [f"struct added: {n}" for n in sorted(set(new["structs"]) - set(old["structs"]))]
    for s in sorted(shared):
        (os_, oa, ooff), (ns, na, noff) = lo[s], ln[s]
        if (os_, oa) != (ns, na):
            breaks.append(f"struct {s}: size/align {os_}/{oa} -> {ns}/{na}")
        for fld, off in ooff.items():
            if fld in noff and noff[fld] != off:
                breaks.append(f"struct {s}: field {fld} moved from offset {off} to {noff[fld]}")
        for fld, ty in shared[s].items():
            nty = new["structs"][s].get(fld)
            if nty is not None and nty != ty:
                breaks.append(f"struct {s}: field {fld} type {ty} -> {nty}")
        renamed = [f for f in shared[s] if f not in new["structs"][s]]
        if renamed:
            adds.append(f"struct {s}: field(s) renamed or removed: {', '.join(renamed)} (layout unchanged)")

    print(
        f"old: {shown['old']} (EKT_ABI_VERSION {old['abi']}, {len(old['funcs'])} functions, {len(old['structs'])} structs)"
    )
    print(
        f"new: {shown['new']} (EKT_ABI_VERSION {new['abi']}, {len(new['funcs'])} functions, {len(new['structs'])} structs)"
    )
    for x in adds:
        print(f"  + {x}")
    for x in breaks:
        print(f"  ! {x}")

    if duplicates:
        print(
            f"{len(duplicates)} duplicate enumerator value(s) in the new header: "
            "give each enumerator its own value (an EKT_ABI_VERSION bump does not excuse this)"
        )
        return 1
    if not breaks:
        print("ok: the new header is ABI-compatible with the old one")
        return 0
    if old["abi"] is not None and new["abi"] is not None and new["abi"] > old["abi"]:
        print(f"ok: {len(breaks)} breaking change(s), announced by EKT_ABI_VERSION {old['abi']} -> {new['abi']}")
        return 0
    for x in breaks:
        print("::error title=C ABI break::" + x.replace("\n", "%0A"))
    print(
        f"{len(breaks)} breaking change(s) with EKT_ABI_VERSION still {new['abi']}: "
        "keep the old declarations (add new functions instead) or bump EKT_ABI_VERSION; "
        "see docs/releasing.md"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
