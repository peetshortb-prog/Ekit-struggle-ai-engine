#!/usr/bin/env python3
"""Relative links of a release archive's markdown files.

    scripts/package-links.py rewrite ROOT   (scripts/package-release.sh)
    scripts/package-links.py check ROOT     (scripts/check-archive.sh)

ROOT is the archive's top folder. Every `[text](target)` link outside code
blocks whose target is a relative path is resolved against the file's own
folder. `rewrite` turns a link whose target is not in the archive (a file
that stays in the source repository: the conformance vectors, the fuzz
seeds, the Rust samples, the maintainers' release process) into plain text
that names the repository path, so no link in the archive is dead; it
prints how many it rewrote. `check` exits 1 and names every link that does
not resolve inside ROOT, and prints how many links it checked. Both read and
write UTF-8 with LF line ends and are deterministic (files in sorted order).
"""
import os
import re
import sys

LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)((?:\s+\"[^\"]*\")?)\)")
FENCE = re.compile(r"^(```|~~~)")


def md_files(root):
    out = []
    for d, dirs, files in os.walk(root):
        dirs.sort()
        out += [os.path.join(d, f) for f in sorted(files) if f.endswith(".md")]
    return out


def relative(target):
    return not (re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#") or target.startswith("/"))


def resolve(root, md, target):
    """The archive path a relative link points at, or None when it leaves ROOT."""
    path = target.split("#", 1)[0].split("?", 1)[0]
    if not path:
        return md
    full = os.path.normpath(os.path.join(os.path.dirname(md), path))
    if os.path.relpath(full, root).startswith(".."):
        return None
    return full


def walk(root, md, on_link):
    """Calls on_link(match) for every link outside code; returns the new text."""
    with open(md, encoding="utf-8") as f:
        lines = f.read().split("\n")
    fenced = False
    out = []
    for line in lines:
        if FENCE.match(line.strip()):
            fenced = not fenced
            out.append(line)
            continue
        if fenced:
            out.append(line)
            continue
        # A link that starts inside an inline code span is code, not a link.
        spans = [(c.start(), c.end()) for c in re.finditer(r"`[^`]*`", line)]

        def outside(m):
            if any(s < m.start() < e for s, e in spans):
                return m.group(0)
            return on_link(m)

        out.append(LINK.sub(outside, line))
    return "\n".join(out)


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("rewrite", "check"):
        sys.stderr.write(__doc__)
        return 2
    mode, root = sys.argv[1], os.path.abspath(sys.argv[2])
    total = 0
    changed = 0
    dead = []
    for md in md_files(root):
        def on_link(m):
            nonlocal total, changed
            bang, text, target, title = m.groups()
            if not relative(target):
                return m.group(0)
            total += 1
            to = resolve(root, md, target)
            if to is not None and os.path.exists(to):
                return m.group(0)
            if mode == "check":
                dead.append(f"{os.path.relpath(md, root)}: {target}")
                return m.group(0)
            changed += 1
            # The repository path the link meant: the archive mirrors the
            # repository's top folders for the markdown it ships.
            repo = os.path.relpath(os.path.normpath(os.path.join(os.path.dirname(md), target.split("#", 1)[0])), root)
            repo = repo.replace(os.sep, "/")
            if bang:
                return f"{text} (`{repo}` in the source repository)"
            return f"{text} (`{repo}` in the source repository)"
        new = walk(root, md, on_link)
        if mode == "rewrite":
            with open(md, "w", encoding="utf-8", newline="\n") as f:
                f.write(new)
    if mode == "rewrite":
        print(f"{changed} of {total} relative links point outside the archive: named as repository paths")
        return 0
    for d in dead:
        print(f"dead link: {d}")
    print(f"{total} relative links in {len(md_files(root))} markdown files, {len(dead)} dead")
    return 1 if dead else 0


if __name__ == "__main__":
    sys.exit(main())
