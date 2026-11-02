#!/usr/bin/env python3
"""Rename Ekit -> Verdikt across a git checkout (contents and paths). Re-runnable.

usage: rename_verdikt.py <repo-dir>
Binary files (by NUL byte) are left alone; file magics stay.
"""
import os, re, subprocess, sys

ROOT = sys.argv[1]
# Order matters: longest / most specific first.
SUBS = [
    # repos and paths
    (r"Ekit-struggle-ai-engine", "verdikt"),
    (r"peetshortb-prog/Ekit-workbench", "peetshortb-prog/verdikt-workbench"),
    (r"Ekit-workbench", "verdikt-workbench"),
    (r"ekit-workbench", "verdikt-workbench"),
    (r"ultimate-ai-engine", "verdikt"),
    (r"zephyr-workbench", "verdikt-workbench"),
    (r"peetshortb-prog/ekit\b", "peetshortb-prog/verdikt"),
    # file extensions
    (r"\.ekreplay\b", ".vdkreplay"), (r"\bekreplay\b", "vdkreplay"),
    (r"\.uaereplay\b", ".vdkreplay"), (r"\buaereplay\b", "vdkreplay"),
    (r"\.ektrain\b", ".vdktrain"), (r"\.uaetrain\b", ".vdktrain"),
    # C API
    (r"\bEKT_", "VDK_"), (r"\bEkt(?=[A-Z_])", "Vdk"), (r"\bekt_", "vdk_"),
    (r"(?<![A-Za-z])libekt(?=[._])", "libvdk"),
    (r"\bekt\.(h|dll|lib|so|dylib|a)\b", r"vdk.\1"), (r"\bekt\.dll\.lib\b", "vdk.dll.lib"),
    (r"(?<=[\"'/\\ ])ekt(?=[\"'])", "vdk"),       # "ekt" library name strings (DllImport, link)
    (r"-lekt\b", "-lvdk"), (r"\bekt-host\b", "vdk-host"), (r"\bekt library\b", "vdk library"),
    (r"\bekt_host\b", "vdk_host"), (r"_ekt-", "_vdk-"), (r"\bekt-", "vdk-"), (r"\bekt\b", "vdk"), (r"\bekt_core\.h\b", "vdk_core.h"),
    # product / crate names
    (r"\bekit_core\b", "verdikt_core"), (r"\bekit_ffi\b", "verdikt_ffi"), (r"\bekit_remote\b", "verdikt_remote"),
    (r"\bekit-(core|ffi|remote|check|view)\b", r"verdikt-\1"),
    (r"com\.ekit\.", "com.verdikt."),
    (r"EKIT", "VERDIKT"), (r"Ekit", "Verdikt"), (r"(?<![A-Za-z])ekit", "verdikt"),
]
SUBS = [(re.compile(a), b) for a, b in SUBS]

def rename(s):
    for rx, rep in SUBS:
        s = rx.sub(rep, s)
    return s

files = subprocess.check_output(["git", "-C", ROOT, "ls-files", "-z"]).decode().split("\0")
changed = moved = 0
for f in [x for x in files if x]:
    p = os.path.join(ROOT, f)
    if os.path.islink(p) or not os.path.isfile(p):
        continue
    b = open(p, "rb").read()
    if b"\0" not in b[:8192]:
        try:
            t = b.decode("utf-8")
        except UnicodeDecodeError:
            t = None
        if t is not None:
            n = rename(t)
            if n != t:
                open(p, "w", encoding="utf-8", newline="").write(n); changed += 1
# paths: deepest first so directory renames don't break child paths
for f in sorted([x for x in files if x], key=lambda x: -x.count("/")):
    parts = f.split("/")
    new = "/".join(rename(x) for x in parts)
    if new != f and os.path.exists(os.path.join(ROOT, f)):
        os.makedirs(os.path.dirname(os.path.join(ROOT, new)) or ".", exist_ok=True)
        subprocess.check_call(["git", "-C", ROOT, "mv", "-k", f, new]); moved += 1
# remove now-empty dirs
for d, _, _ in sorted(os.walk(ROOT), key=lambda x: -x[0].count("/")):
    if ".git" in d.split(os.sep): continue
    try: os.rmdir(d)
    except OSError: pass
print(f"contents changed: {changed}, paths moved: {moved}")
