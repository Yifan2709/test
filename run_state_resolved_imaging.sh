#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR="/path/to/dataset"
REFERENCE_DATASET_DIR="/path/to/reference/dataset"
OUTPUT_DIR="output"
PYTHON_BIN="${PYTHON_BIN:-python}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

printf '数据目录：%s\n' "$DATASET_DIR"
printf '参考图目录：%s\n' "$REFERENCE_DATASET_DIR"
printf '输出目录：%s\n' "$OUTPUT_DIR"
printf 'Python：%s\n\n' "$PYTHON_BIN"

"$PYTHON_BIN" state_resolved_imaging.py \
    --dataset-dir "$DATASET_DIR" \
    --reference-dataset-dir "$REFERENCE_DATASET_DIR" \
    --output-dir "$OUTPUT_DIR"
