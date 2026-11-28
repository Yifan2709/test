#!/usr/bin/env python3
import argparse
import csv
import re
import subprocess
import sys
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
        help="扫描根目录，例如 /path/to/root/data_20261127/abcdefg",
    )
    parser.add_argument("--reference-dataset-dir", required=True, help="共用参考图目录")
    parser.add_argument("--output-dir", default="output", help="批量结果输出目录")
    return parser.parse_known_args()


def discover_datasets(scan_root):
    datasets = []
    for path in scan_root.iterdir():
        if not path.is_dir():
            continue
        match = DIRECTORY_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        values = tuple(float(value) for value in match.group("parameters").split("_"))
        datasets.append((values, path))
    datasets.sort(key=lambda item: item[0])
    return datasets


def write_summary(output_dir, rows):
    fieldnames = [
        *PARAMETER_NAMES,
        "dataset_dir",
        "status",
        "message",
    ]
    summary_path = output_dir / "scan_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"批量扫描汇总：{summary_path}")


def run():
    args, forwarded_args = parse_args()
    scan_root = Path(args.scan_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    analysis_script = Path(__file__).resolve().with_name("state_resolved_imaging.py")

    if not scan_root.is_dir():
        raise SystemExit(f"扫描根目录不存在：{scan_root}")
    if not analysis_script.is_file():
        raise SystemExit(f"找不到分析脚本：{analysis_script}")

    datasets = discover_datasets(scan_root)
    if not datasets:
        raise SystemExit(
            f"{scan_root} 下没有符合“8 个数值参数以下划线连接，并以 __ 或 __n（n 为整数）结尾”格式的子目录。"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    failed_count = 0

    for index, (parameter_values, dataset_dir) in enumerate(datasets, start=1):
        print(f"\n[{index}/{len(datasets)}] {dataset_dir.name}", flush=True)
        dataset_output = output_dir / dataset_dir.name
        dataset_output.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-u",
            str(analysis_script),
            "--dataset-dir",
            str(dataset_dir),
            "--reference-dataset-dir",
            args.reference_dataset_dir,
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
                print(line, end="", flush=True)
                log_lines.append(line)
            return_code = process.wait()
            log = "".join(log_lines)
        except OSError as error:
            log = f"{error}\n"
            return_code = 1
            print(log, end="", flush=True)

        (dataset_output / "run.log").write_text(log, encoding="utf-8")
        status = "completed" if return_code == 0 else "failed"
        message = "" if return_code == 0 else f"Python 退出码：{return_code}"
        failed_count += return_code != 0

        row = dict(zip(PARAMETER_NAMES, parameter_values))
        row.update(
            dataset_dir=str(dataset_dir),
            status=status,
            message=message,
        )
        rows.append(row)

    write_summary(output_dir, rows)
    print(f"扫描结束：{len(datasets) - failed_count} 组完成，{failed_count} 组失败。")
    return 1 if failed_count else 0


if __name__ == "__main__":
    raise SystemExit(run())
