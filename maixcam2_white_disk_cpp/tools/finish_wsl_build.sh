#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
alias_dir="$project_dir/../.maixpy/build-bin"
mkdir -p "$alias_dir"
printf '#!/bin/sh\nexec /usr/bin/python3 "$@"\n' > "$alias_dir/python"
chmod +x "$alias_dir/python"
export PATH="$alias_dir:$PATH"

if [[ "${1:-}" == "--configure" ]]; then
    cmake -S "$project_dir" -B "$project_dir/build"
fi
cmake --build "$project_dir/build" -j 4
