#!/usr/bin/env python3
"""The licence texts of the third-party code linked into the ekt C library.

    python3 scripts/third-party-licenses.py --out DIR [--triple TRIPLE] [--full]

Writes into DIR:

  THIRD-PARTY-LICENSES.txt        for every crate whose code is in the
                                  library (the SBOM's `required` crates of
                                  crates.io, as scripts/sbom.py finds them:
                                  normal edges, not through a proc-macro),
                                  its name, version and licence expression,
                                  then the text of each licence or notice
                                  file the crate ships (LICENSE*, LICENCE*,
                                  COPYING*, NOTICE*, COPYRIGHT*), read from
                                  the crate's own source in the cargo
                                  registry (`cargo metadata`)
  THIRD-PARTY-LICENSES-rust-std.html
                                  the toolchain's COPYRIGHT-library.html:
                                  the notices of the Rust standard library
                                  and the crates it vendors, which every
                                  Rust library links statically (when the
                                  toolchain has its documentation; else the
                                  .txt says where to find it)

No tool to install; standard library only (Python 3.8+). The output is a
pure function of Cargo.lock, the options and the toolchain: crates in name
order, files in name order, LF line ends.
"""

import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sbom  # noqa: E402  (this folder's sbom.py: the same crate walk)

FILES = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE|COPYRIGHT)", re.I)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--triple")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()

    in_lib = sbom.linked(sbom.tree_args(a.triple, full=a.full))
    meta = json.loads(sbom.run(["cargo", "metadata", "--format-version", "1", "--locked"]))
    out = []
    head = (
        "Third-party licences of the ekt C library\n"
        "==========================================\n\n"
        "The library is MIT OR Apache-2.0 (LICENSE-MIT, LICENSE-APACHE, NOTICE).\n"
        "It links the code of the crates below and the Rust standard library\n"
        "(see THIRD-PARTY-LICENSES-rust-std.html). Each crate's licence\n"
        "expression is as its Cargo.toml states it; the texts follow, as the\n"
        "crate ships them. Crates that only run while the library is built\n"
        "(proc-macros and what they use) are listed in the SBOM with scope\n"
        "\"excluded\" and are not part of the binary.\n"
    )
    out.append(head)
    pkgs = sorted(
        (p for p in meta["packages"] if p["source"] == sbom.CRATES_IO and (p["name"], p["version"]) in in_lib),
        key=lambda p: (p["name"], p["version"]),
    )
    for p in pkgs:
        d = os.path.dirname(p["manifest_path"])
        out.append("\n" + "=" * 72 + "\n%s %s  (%s)\n" % (p["name"], p["version"], p.get("license") or "no licence expression") + "=" * 72 + "\n")
        texts = sorted(f for f in os.listdir(d) if FILES.match(f) and os.path.isfile(os.path.join(d, f)))
        if not texts:
            out.append("\n(the crate ships no licence file; its licence expression is above)\n")
        for f in texts:
            with open(os.path.join(d, f), encoding="utf-8", errors="replace") as fh:
                body = fh.read().replace("\r\n", "\n").rstrip("\n")
            out.append("\n--- %s ---\n\n%s\n" % (f, body))

    sysroot = sbom.run(["rustc", "--print", "sysroot"]).decode().strip()
    std = os.path.join(sysroot, "share", "doc", "rust", "COPYRIGHT-library.html")
    rv = sbom.rustc_version()
    out.append("\n" + "=" * 72 + "\nThe Rust standard library (rustc %s)  (MIT OR Apache-2.0)\n" % rv + "=" * 72 + "\n")
    os.makedirs(a.out, exist_ok=True)
    html = os.path.join(a.out, "THIRD-PARTY-LICENSES-rust-std.html")
    if os.path.isfile(std):
        with open(std, "rb") as fh:
            data = fh.read().replace(b"\r\n", b"\n")
        with open(html, "wb") as fh:
            fh.write(data)
        out.append(
            "\nIts notices, and those of the crates it vendors, are the toolchain's\n"
            "COPYRIGHT-library.html, shipped beside this file as\n"
            "THIRD-PARTY-LICENSES-rust-std.html.\n"
        )
    else:
        out.append(
            "\nThe toolchain that built this archive had no documentation installed:\n"
            "the notices are share/doc/rust/COPYRIGHT-library.html of rustc %s\n"
            "(`rustup component add rust-docs`), also at\n"
            "https://github.com/rust-lang/rust/blob/%s/COPYRIGHT.\n" % (rv, rv)
        )
    with open(os.path.join(a.out, "THIRD-PARTY-LICENSES.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(out))
    print(
        "licences: %d linked crates%s -> %s"
        % (len(pkgs), ", the Rust standard library's notices" if os.path.isfile(std) else "", a.out)
    )


if __name__ == "__main__":
    sys.exit(main())
