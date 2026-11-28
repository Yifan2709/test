#!/usr/bin/env python3
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import subprocess
import sys
import threading
from pathlib import Path


PARAMETER_NAMES = (
    "frequency",
    "power",
    "strobe_frequency",
    "probe_duty_cycle",
    "pulse_count",
    "trap_strength",
    "horizontal_compensation_field",
    "vertical_compensation_field",
)
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
DIRECTORY_PATTERN = re.compile(
    r"^(?P<parameters>" + r"_".join([NUMBER] * 8) + r")__(?:\d+)?$"
)
PRINT_LOCK = threading.Lock()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "扫描由八个数值参数组成的子目录，并批量运行态分辨成像分析。"
            "其他参数会原样传给 state_resolved_imaging.py。"
        )
    )
    parser.add_argument(
        "--scan-root",
        required=True,
        nargs="+",
        help="一个或两个扫描根目录；相同参数组合由后面的目录覆盖",
    )
    parser.add_argument(
        "--reference-dataset-dir",
        help="共用参考图目录；省略时使用每个最终选中数据目录的父目录",
    )
    parser.add_argument("--output-dir", default="output", help="批量结果输出目录")
    parser.add_argument("--workers", type=int, default=8, help="同时运行的独立分析任务数")
    return parser.parse_known_args()


def discover_datasets(scan_roots):
    selected = {}
    for scan_root in scan_roots:
        for path in scan_root.iterdir():
            if not path.is_dir():
                continue
            match = DIRECTORY_PATTERN.fullmatch(path.name)
            if match is None:
                continue
            values = tuple(float(value) for value in match.group("parameters").split("_"))
            selected[values] = (values, path)
    return [selected[key] for key in sorted(selected)]


def write_summary(output_dir, rows):
    fieldnames = [
        *PARAMETER_NAMES,
        "dataset_dir",
        "status",
        "message",
        "initial_count",
        "good_count",
        "lost_count",
        "f1_like_count",
        "S_good",
        "loss_rate",
        "depump_rate",
        "S_purity",
        "S_fisher",
    ]
    summary_path = output_dir / "scan_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"批量扫描汇总：{summary_path}")


def run_dataset(
    position, total, parameter_values, dataset_dir, output_dir,
    reference_dataset_dir, analysis_script, forwarded_args,
):
    dataset_output = output_dir / dataset_dir.name
    dataset_output.mkdir(parents=True, exist_ok=True)
    prefix = f"[{position}/{total}] {dataset_dir.name}"
    with PRINT_LOCK:
        print(f"\n{prefix} 开始", flush=True)

    command = [
        sys.executable,
        "-u",
        str(analysis_script),
        "--dataset-dir",
        str(dataset_dir),
        "--reference-dataset-dir",
        reference_dataset_dir,
        "--output-dir",
        str(dataset_output),
        *forwarded_args,
    ]

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        log_lines = []
        for line in process.stdout:
            with PRINT_LOCK:
                print(f"{prefix} | {line}", end="", flush=True)
            log_lines.append(line)
        return_code = process.wait()
        log = "".join(log_lines)
    except OSError as error:
        log = f"{error}\n"
        return_code = 1
        with PRINT_LOCK:
            print(f"{prefix} | {log}", end="", flush=True)

    (dataset_output / "run.log").write_text(log, encoding="utf-8")
    status = "completed" if return_code == 0 else "failed"
    message = "" if return_code == 0 else f"Python 退出码：{return_code}"
    row = dict(zip(PARAMETER_NAMES, parameter_values))
    row.update(dataset_dir=str(dataset_dir), status=status, message=message)

    if return_code == 0:
        try:
            scores = json.loads((dataset_output / "scores.json").read_text(encoding="utf-8"))
            for key in (
                "initial_count", "good_count", "lost_count", "f1_like_count",
                "S_good", "loss_rate", "depump_rate", "S_purity", "S_fisher",
            ):
                row[key] = scores.get(key)
        except (OSError, json.JSONDecodeError) as error:
            row["status"] = "failed"
            row["message"] = f"无法读取 scores.json：{error}"

    with PRINT_LOCK:
        print(f"{prefix} 结束：{row['status']}", flush=True)
    return position, row


def run():
    args, forwarded_args = parse_args()
    scan_roots = [Path(path).expanduser().resolve() for path in args.scan_root]
    output_dir = Path(args.output_dir).expanduser().resolve()
    analysis_script = Path(__file__).resolve().with_name("state_resolved_imaging.py")

    if args.workers <= 0:
        raise SystemExit("workers 必须是正整数。")
    if len(scan_roots) > 2:
        raise SystemExit("最多支持两个扫描根目录。")
    for scan_root in scan_roots:
        if not scan_root.is_dir():
            raise SystemExit(f"扫描根目录不存在：{scan_root}")
    if not analysis_script.is_file():
        raise SystemExit(f"找不到分析脚本：{analysis_script}")

    datasets = discover_datasets(scan_roots)
    if not datasets:
        raise SystemExit(
            "扫描根目录下没有符合“8 个数值参数以下划线连接，并以 __ 或 __n（n 为整数）结尾”格式的子目录。"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"发现 {len(datasets)} 组去重数据，并行任务数：{args.workers}", flush=True)
    rows = [None] * len(datasets)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                run_dataset,
                index,
                len(datasets),
                parameter_values,
                dataset_dir,
                output_dir,
                args.reference_dataset_dir or str(dataset_dir.parent),
                analysis_script,
                forwarded_args,
            )
            for index, (parameter_values, dataset_dir) in enumerate(datasets, start=1)
        ]
        for future in as_completed(futures):
            position, row = future.result()
            rows[position - 1] = row

    write_summary(output_dir, rows)
    failed_count = sum(row["status"] == "failed" for row in rows)
    print(f"扫描结束：{len(datasets) - failed_count} 组完成，{failed_count} 组失败。")
    return 1 if failed_count else 0


if __name__ == "__main__":
    raise SystemExit(run())
