#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT_1="/path/to/first/dataset/root"
DATASET_ROOT_2=""
OUTPUT_DIR="${OUTPUT_DIR:-output}"
SCAN_CONFIG="${SCAN_CONFIG:-analysis_config.json}"
PYTHON_BIN="${PYTHON_BIN:-python}"
WORKERS="${WORKERS:-8}"
FILELIST="${FILELIST:-Filelist.list}"
FIXED_PARAMS=(
    # "frequency=8.1"
)

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -f "$FILELIST" ]]; then
    FIXED_ARGS=()
    for fixed in ${FIXED_PARAMS[@]+"${FIXED_PARAMS[@]}"}; do
        FIXED_ARGS+=(--fixed-param "$fixed")
    done
    printf '扫描清单：%s\n' "$FILELIST"
    printf '固定参数：%s\n' "${FIXED_PARAMS[*]:-未设置}"
    printf '输出目录：%s\n' "$OUTPUT_DIR"
    printf '并行任务数：%s\n' "$WORKERS"
    printf 'Python：%s\n\n' "$PYTHON_BIN"
    "$PYTHON_BIN" scan_filelist.py \
        --filelist "$FILELIST" \
        --output-dir "$OUTPUT_DIR" \
        --scan-config "$SCAN_CONFIG" \
        --workers "$WORKERS" \
        ${FIXED_ARGS[@]+"${FIXED_ARGS[@]}"} \
        "$@"
    exit $?
fi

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
