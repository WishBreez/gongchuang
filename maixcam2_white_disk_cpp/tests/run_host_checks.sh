#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output="$(mktemp /tmp/white-disk-host-checks.XXXXXX)"
trap 'rm -f "$output"' EXIT
g++ -std=c++17 -O2 -I"$project_dir/main/src" \
    "$project_dir/tests/host_checks.cpp" \
    "$project_dir/main/src/disk_locator.cpp" \
    "$project_dir/main/src/telemetry_protocol.cpp" \
    "$project_dir/main/src/telemetry_serial.cpp" \
    "$project_dir/main/src/material_locator.cpp" \
    $(pkg-config --cflags --libs opencv4) -lutil -o "$output"
"$output" "$@"
