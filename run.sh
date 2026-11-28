#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT="/path/to/root/data_20261127/abcdefg"
OUTPUT_DIR="output"
PYTHON_BIN="${PYTHON_BIN:-python}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

printf '数据及参考图目录：%s\n' "$DATASET_ROOT"
printf '输出目录：%s\n' "$OUTPUT_DIR"
printf 'Python：%s\n\n' "$PYTHON_BIN"

"$PYTHON_BIN" scan_state_resolved.py \
    --scan-root "$DATASET_ROOT" \
    --reference-dataset-dir "$DATASET_ROOT" \
    --output-dir "$OUTPUT_DIR"
