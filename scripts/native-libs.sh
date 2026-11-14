#!/usr/bin/env bash
# The system libraries a program that links the static ekt library needs,
# as one line (rustc --print native-static-libs), for BUILD-INFO.txt's
# "static link:" line (EKT_NATIVE_LIBS of scripts/package-release.sh).
#
#   scripts/native-libs.sh KIND TRIPLE TARGET_DIR
#
#   KIND        cpu (--no-default-features --features alloc-hooks) or full
#               (--features gpu,remote): the features of the archive
#   TRIPLE      the Rust target the library was built for
#   TARGET_DIR  a folder of its own for this debug build of the library (so
#               the release build is not redone)
#
# Prints nothing and exits 0 for a target whose static library needs no
# system library line (rustc prints none); scripts/build-release.sh and
# .github/workflows/release.yml both use it.
set -euo pipefail
kind=${1:?usage: native-libs.sh KIND TRIPLE TARGET_DIR}
triple=${2:?usage: native-libs.sh KIND TRIPLE TARGET_DIR}
tdir=${3:?usage: native-libs.sh KIND TRIPLE TARGET_DIR}
f=(--no-default-features --features alloc-hooks)
if [ "$kind" = full ]; then f=(--features gpu,remote); fi
cargo rustc --locked --color never -p ekit-ffi "${f[@]}" --lib --target "$triple" --target-dir "$tdir" \
  -- --print native-static-libs 2>&1 | tr -d '\r' | sed -n 's/.*native-static-libs: //p' | tail -n 1
