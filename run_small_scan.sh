#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SMALL_SCAN_COUNT="${SMALL_SCAN_COUNT:-2}"

exec bash "$SCRIPT_DIR/run.sh" \
    --max-datasets "$SMALL_SCAN_COUNT" \
    --workers 2 \
    --output-dir output_smoke_test \
    "$@"
