#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export SCAN_CONFIG="${SCAN_CONFIG:-$SCRIPT_DIR/analysis_config_6.json}"

exec bash "$SCRIPT_DIR/run.sh" \
    --output-dir output_6param \
    "$@"
