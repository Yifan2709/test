#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT_1="/path/to/first/dataset/root"
DATASET_ROOT_2=""
OUTPUT_DIR="output"
SCAN_CONFIG="${SCAN_CONFIG:-analysis_config.json}"
PYTHON_BIN="${PYTHON_BIN:-python}"
WORKERS=8

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

SCAN_ROOTS=("$DATASET_ROOT_1")
if [[ -n "$DATASET_ROOT_2" ]]; then
    SCAN_ROOTS+=("$DATASET_ROOT_2")
fi

printf '第一数据目录：%s\n' "$DATASET_ROOT_1"
printf '第二数据目录：%s\n' "${DATASET_ROOT_2:-未设置}"
printf '输出目录：%s\n' "$OUTPUT_DIR"
printf '扫描配置：%s\n' "$SCAN_CONFIG"
printf '并行任务数：%s\n' "$WORKERS"
printf 'Python：%s\n\n' "$PYTHON_BIN"

"$PYTHON_BIN" scan_state_resolved.py \
    --scan-root "${SCAN_ROOTS[@]}" \
    --output-dir "$OUTPUT_DIR" \
    --scan-config "$SCAN_CONFIG" \
    --workers "$WORKERS" \
    "$@"
