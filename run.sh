#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT_1="/path/to/first/dataset/root"
DATASET_ROOT_2="/path/to/second/dataset/root"
OUTPUT_DIR="output"
PYTHON_BIN="${PYTHON_BIN:-python}"
WORKERS=8

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

printf '第一数据目录：%s\n' "$DATASET_ROOT_1"
printf '第二数据目录（相同参数优先）：%s\n' "$DATASET_ROOT_2"
printf '输出目录：%s\n' "$OUTPUT_DIR"
printf '并行任务数：%s\n' "$WORKERS"
printf 'Python：%s\n\n' "$PYTHON_BIN"

"$PYTHON_BIN" scan_state_resolved.py \
    --scan-root "$DATASET_ROOT_1" "$DATASET_ROOT_2" \
    --output-dir "$OUTPUT_DIR" \
    --workers "$WORKERS"
