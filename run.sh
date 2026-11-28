#!/usr/bin/env bash
set -euo pipefail

SCAN_ROOT="/path/to/root/data_20261127/abcdefg"
REFERENCE_DATASET_DIR="/path/to/reference/dataset"
OUTPUT_DIR="output"
PYTHON_BIN="${PYTHON_BIN:-python}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

printf '扫描根目录：%s\n' "$SCAN_ROOT"
printf '参考图目录：%s\n' "$REFERENCE_DATASET_DIR"
printf '输出目录：%s\n' "$OUTPUT_DIR"
printf 'Python：%s\n\n' "$PYTHON_BIN"

"$PYTHON_BIN" scan_state_resolved.py \
    --scan-root "$SCAN_ROOT" \
    --reference-dataset-dir "$REFERENCE_DATASET_DIR" \
    --output-dir "$OUTPUT_DIR"
