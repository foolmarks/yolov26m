#!/usr/bin/env bash
# Cross-compile mjpeg120_insight for the Modalix DevKit (ARM64). Run inside the Neat SDK container.
set -euo pipefail
cd "$(dirname "$0")"
: "${SYSROOT:?run inside the Neat SDK container}"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_SYSROOT="${SYSROOT}" \
  -DCMAKE_FIND_ROOT_PATH="${SYSROOT}" \
  -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER \
  -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=ONLY \
  -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY \
  -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY
cmake --build build --parallel
file build/mjpeg120_insight
