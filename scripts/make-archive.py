#!/usr/bin/env python3
"""Pack a directory into a reproducible .tar.gz or .zip.

    python3 scripts/make-archive.py ARCHIVE STAGE NAME

Packs STAGE/NAME (a folder) as NAME/... into ARCHIVE (.tar.gz or .zip, by
its extension). The same files give the same bytes on any run and any
machine with the same Python: entries sorted by path, every timestamp set
to SOURCE_DATE_EPOCH (else 2000-01-01), owner 0/0 with no names, modes
0755 for folders and for files under bin/, 0644 for everything else, no
gzip file name or time. GNU tar's flags for this differ from BSD tar's
(macOS) and Windows has no zip, so the release uses this everywhere.
"""

import gzip
import io
import os
import sys
import tarfile
import time
import zipfile


def entries(stage, name):
    out = []
    top = os.path.join(stage, name)
    for dirpath, dirnames, filenames in os.walk(top):
        rel = os.path.relpath(dirpath, stage).replace(os.sep, "/")
        out.append((rel, None))
        for f in filenames:
            out.append((rel + "/" + f, os.path.join(dirpath, f)))
    return sorted(out)


def mode(rel, is_dir):
    if is_dir or "/bin/" in rel:
        return 0o755
    return 0o644


def main():
    if len(sys.argv) != 4:
        sys.stderr.write(__doc__)
        return 2
    archive, stage, name = sys.argv[1:]
    epoch = int(os.environ.get("SOURCE_DATE_EPOCH") or 946684800)
    files = entries(stage, name)
    if archive.endswith(".zip"):
        # Zip times are local DOS times from 1980; store the UTC date.
        dt = time.gmtime(max(epoch, 315532800))[:6]
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for rel, path in files:
                is_dir = path is None
                info = zipfile.ZipInfo(rel + ("/" if is_dir else ""), date_time=dt)
                info.create_system = 3  # unix, so the modes below are read
                info.external_attr = ((0o040000 if is_dir else 0o100000) | mode(rel, is_dir)) << 16
                if is_dir:
                    z.writestr(info, b"")
                else:
                    info.compress_type = zipfile.ZIP_DEFLATED
                    with open(path, "rb") as f:
                        z.writestr(info, f.read(), compresslevel=9)
    elif archive.endswith(".tar.gz"):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as t:
            for rel, path in files:
                is_dir = path is None
                info = tarfile.TarInfo(rel)
                info.mtime = epoch
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mode = mode(rel, is_dir)
                if is_dir:
                    info.type = tarfile.DIRTYPE
                    t.addfile(info)
                else:
                    with open(path, "rb") as f:
                        data = f.read()
                    info.size = len(data)
                    t.addfile(info, io.BytesIO(data))
        with open(archive, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as g:
                g.write(buf.getvalue())
    else:
        sys.stderr.write("make-archive.py: %s: not .tar.gz or .zip\n" % archive)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
