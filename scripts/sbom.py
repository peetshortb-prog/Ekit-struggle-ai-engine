#!/usr/bin/env python3
"""Write a CycloneDX 1.5 SBOM (JSON) of the ekt C library, from cargo.

    python3 scripts/sbom.py --out FILE [--triple TRIPLE | --all-targets]
                            [--full | --all-features] [--version V]

Lists every crate compiled for the library (normal and build dependencies,
never dev-dependencies) as `cargo tree -p ekit-ffi` resolves them (and
ekit-remote for --full), with the dependency edges: name, version, licence,
source (purl), and the SHA-256 checksum Cargo.lock records for every
crates.io crate. A crate whose code ends up in the library has scope
`required`; a crate that only runs while it is built (a proc-macro, what a
proc-macro or a build script uses) has scope `excluded`, with a
description saying so. The Rust standard library, which every Rust library
links statically, is listed as one more `required` component (the
toolchain's version). No tool to install (cargo-cyclonedx is not needed): it reads
`cargo tree`, `cargo metadata` and Cargo.lock, standard library only (Python
3.8+), so it runs the same on a developer's PC and in CI.

  --triple T      resolve for that target (default: the host, `rustc -vV`)
  --all-targets   every platform's dependencies (the release-wide SBOM)
  --full          the full build's features (ekit-ffi/gpu, ekit-ffi/remote)
  --all-features  every feature of every workspace crate
  --version V     the version recorded for the library (default: Cargo.toml)

The output is a pure function of the commit and the options: the timestamp
is the commit date (SOURCE_DATE_EPOCH when set) and the serial number is
derived from the content, so two runs give the same bytes.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRATES_IO = "registry+https://github.com/rust-lang/crates.io-index"


def run(cmd):
    return subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout


def lock_checksums():
    """(name, version) -> sha256 hex, from Cargo.lock (no TOML parser needed)."""
    sums = {}
    with open(os.path.join(ROOT, "Cargo.lock"), encoding="utf-8") as f:
        text = f.read()
    for block in text.split("[[package]]")[1:]:
        name = re.search(r'^name = "([^"]+)"', block, re.M)
        ver = re.search(r'^version = "([^"]+)"', block, re.M)
        cks = re.search(r'^checksum = "([0-9a-f]{64})"', block, re.M)
        if name and ver and cks:
            sums[(name.group(1), ver.group(1))] = cks.group(1)
    return sums


def tree_args(triple=None, all_targets=False, full=False, all_features=False):
    """The cargo tree target, feature and package arguments, and the roots."""
    args = []
    if all_targets:
        args += ["--target", "all"]
    else:
        if not triple:
            host = run(["rustc", "-vV"]).decode()
            triple = re.search(r"^host: (\S+)", host, re.M).group(1)
        args += ["--target", triple]
    roots = ["ekit-ffi"]
    if full:
        args += ["--features", "ekit-ffi/gpu,ekit-ffi/remote"]
        roots.append("ekit-remote")
    elif all_features:
        args.append("--all-features")
        roots.append("ekit-remote")
    for r in roots:
        args += ["-p", r]
    return args


def linked(args):
    """(name, version) of every crate whose code is in the library: reached
    from the roots by normal edges without passing through a proc-macro
    (build dependencies and what a proc-macro uses run only at build time)."""
    out = set()
    stack = []  # build-only flag by depth
    line_re = re.compile(r"^(\d+)(\S+) v(\S+)(.*)$")
    tree = ["cargo", "tree", "--locked", "-e", "normal", "--no-dedupe", "--prefix", "depth", "-f", "{p}"]
    for line in run(tree + args).decode().splitlines():
        m = line_re.match(line)
        if not m:
            continue
        depth = int(m.group(1))
        del stack[depth:]
        build_only = (stack[-1] if stack else False) or "(proc-macro)" in m.group(4)
        stack.append(build_only)
        if not build_only:
            out.add((m.group(2), m.group(3)))
    return out


def rustc_version():
    v = run(["rustc", "-vV"]).decode()
    return re.search(r"^release: (\S+)", v, re.M).group(1)


def source_date():
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if not epoch:
        try:
            epoch = run(["git", "log", "-1", "--format=%ct"]).decode().strip()
        except (OSError, subprocess.CalledProcessError):
            epoch = "0"
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(epoch)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--triple")
    g.add_argument("--all-targets", action="store_true")
    f = ap.add_mutually_exclusive_group()
    f.add_argument("--full", action="store_true")
    f.add_argument("--all-features", action="store_true")
    ap.add_argument("--version")
    a = ap.parse_args()

    # cargo tree resolves features for ekit-ffi alone, the way `cargo build
    # -p ekit-ffi` does (cargo metadata unifies them across the workspace,
    # and ekit-remote always turns the GPU engine on).
    tree = ["cargo", "tree", "--locked", "-e", "normal,build", "--prefix", "depth", "-f", "{p}"]
    if a.all_targets:
        scope = "all targets"
    else:
        triple = a.triple
        if not triple:
            host = run(["rustc", "-vV"]).decode()
            triple = re.search(r"^host: (\S+)", host, re.M).group(1)
        scope = triple
    if a.full:
        variant = "full (gpu, remote)"
    elif a.all_features:
        variant = "all features"
    else:
        variant = "CPU-only (default features)"
    args = tree_args(None if a.all_targets else triple, a.all_targets, a.full, a.all_features)
    tree += args
    in_lib = linked(args)

    meta = json.loads(run(["cargo", "metadata", "--format-version", "1", "--locked"]))
    pkgs = {p["id"]: p for p in meta["packages"]}
    by_nv = {(p["name"], p["version"]): p["id"] for p in meta["packages"]}
    members = set(meta["workspace_members"])
    by_name = {pkgs[i]["name"]: i for i in members}

    # "<depth><name> v<version>[ (path)][ (proc-macro)][ (*)]", one per line.
    line_re = re.compile(r"^(\d+)(\S+) v(\S+)")
    seen = set()
    edges = {}
    parents = []
    for line in run(tree).decode().splitlines():
        m = line_re.match(line)
        if not m:
            continue
        depth = int(m.group(1))
        pid = by_nv[(m.group(2), m.group(3))]
        del parents[depth:]
        if parents:
            edges.setdefault(parents[-1], set()).add(pid)
        parents.append(pid)
        seen.add(pid)
        edges.setdefault(pid, set())
    edges = {k: sorted(v) for k, v in edges.items()}

    sums = lock_checksums()
    ffi = pkgs[by_name["ekit-ffi"]]
    version = a.version or ffi["version"]

    def ref(pid):
        p = pkgs[pid]
        return "pkg:cargo/%s@%s" % (p["name"], p["version"])

    components = []
    for pid in sorted(seen, key=lambda i: (pkgs[i]["name"], pkgs[i]["version"])):
        if pid == by_name["ekit-ffi"]:
            continue
        p = pkgs[pid]
        c = {
            "type": "library",
            "bom-ref": ref(pid),
            "name": p["name"],
            "version": p["version"],
            "scope": "required" if (p["name"], p["version"]) in in_lib else "excluded",
        }
        if p.get("license"):
            c["licenses"] = [{"expression": p["license"]}]
        if p["source"] == CRATES_IO:
            c["purl"] = ref(pid)
            cks = sums.get((p["name"], p["version"]))
            if cks:
                c["hashes"] = [{"alg": "SHA-256", "content": cks}]
            c["externalReferences"] = [
                {
                    "type": "distribution",
                    "url": "https://crates.io/api/v1/crates/%s/%s/download"
                    % (p["name"], p["version"]),
                }
            ]
        elif p["source"] is None:
            c["description"] = "workspace crate (this repository)"
        else:
            c["description"] = "source: %s" % p["source"]
        if c["scope"] == "excluded":
            c["description"] = (
                "build time only (a proc-macro, or used by one or by a build script): "
                "not linked into the library"
            )
        components.append(c)
    # Every Rust library links the standard library statically.
    rv = rustc_version()
    components.append(
        {
            "type": "library",
            "bom-ref": "pkg:generic/rust-std@%s" % rv,
            "name": "Rust standard library (std, core, alloc and the crates they vendor)",
            "version": rv,
            "scope": "required",
            "licenses": [{"expression": "MIT OR Apache-2.0"}],
            "description": "linked statically from the toolchain (rustc %s); its notices are "
            "THIRD-PARTY-LICENSES-rust-std.html in the archive" % rv,
        }
    )

    bom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": source_date(),
            "tools": {
                "components": [
                    {"type": "application", "name": "scripts/sbom.py (cargo tree, cargo metadata, Cargo.lock)"}
                ]
            },
            "component": {
                "type": "library",
                "bom-ref": "pkg:cargo/ekit-ffi@%s" % ffi["version"],
                "name": "ekt",
                "version": version,
                "description": "Fatelock C library (ekit-ffi); %s; %s" % (variant, scope),
                "licenses": [{"expression": ffi.get("license") or "MIT OR Apache-2.0"}],
            },
        },
        "components": components,
        "dependencies": [
            {"ref": ref(pid), "dependsOn": [ref(d) for d in edges[pid]]}
            for pid in sorted(seen, key=lambda i: (pkgs[i]["name"], pkgs[i]["version"]))
        ],
    }
    body = json.dumps(bom, indent=2, sort_keys=False)
    serial = uuid.uuid5(uuid.NAMESPACE_URL, "ekit-sbom:" + body)
    bom = {"serialNumber": "urn:uuid:%s" % serial, **bom}
    # serialNumber after bomFormat/specVersion reads better; keep a fixed order.
    ordered = {k: bom[k] for k in ("bomFormat", "specVersion", "serialNumber")}
    ordered.update({k: v for k, v in bom.items() if k not in ordered})
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(ordered, fh, indent=2)
        fh.write("\n")
    print(
        "SBOM: %s %s, %d components (%s, %s) -> %s"
        % ("ekt", version, len(components), variant, scope, a.out)
    )


if __name__ == "__main__":
    sys.exit(main())
