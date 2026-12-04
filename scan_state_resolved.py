#!/usr/bin/env python3
import argparse
import csv
import json
import hashlib
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import sys
import threading
from pathlib import Path

from offline_scan.io import load_config, parameter_values_from_directory


SCAN_CONFIG = load_config(Path(__file__).resolve().with_name("analysis_config.json"))
PARAMETER_NAMES = tuple(item["name"] for item in SCAN_CONFIG["parameters"])
PRINT_LOCK = threading.Lock()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "扫描由配置文件中定义的数值参数组成的子目录，并批量运行态分辨成像分析。"
            "其他参数会原样传给 state_resolved_imaging.py。"
        )
    )
    parser.add_argument(
        "--scan-root",
        required=True,
        nargs="+",
        help="扫描根目录；默认保留所有重复实验，每个采集目录独立输出",
    )
    parser.add_argument(
        "--reference-dataset-dir",
        help="共用参考图目录；省略时使用每个最终选中的数据目录",
    )
    parser.add_argument("--output-dir", default="output", help="批量结果输出目录")
    parser.add_argument("--scan-config", default=str(Path(__file__).resolve().with_name("analysis_config.json")),
                        help="扫描参数配置文件；六参数扫描可使用 analysis_config_6.json")
    parser.add_argument("--workers", type=int, default=8, help="同时运行的独立分析任务数")
    parser.add_argument("--max-datasets", type=int,
                        help="只扫描发现的前 N 组数据，用于小规模流程验证")
    parser.add_argument("--legacy-deduplicate", action="store_true",
                        help="显式启用旧逻辑：同参数只保留最后一组；诊断规律时不建议使用")
    parser.add_argument("--batch-id", default="", help="实际实验批次标签（不要填写分析运行时间）")
    parser.add_argument("--timing-version", default="", help="实际波形/时序版本")
    parser.add_argument("--calibration-version", default="", help="实验标定版本")
    return parser.parse_known_args()


def discover_datasets(scan_roots, deduplicate=False, max_datasets=None, config=None):
    config = config or SCAN_CONFIG
    selected = []
    seen_paths = set()
    for scan_root in scan_roots:
        for path in sorted(scan_root.iterdir()):
            if not path.is_dir():
                continue
            parsed = parameter_values_from_directory(path.name, config)
            if parsed is None:
                continue
            path = path.resolve()
            if path in seen_paths:
                continue
            seen_paths.add(path)
            values = tuple(parsed[item["name"]] for item in config["parameters"])
            selected.append((values, path))
    if deduplicate:
        legacy = {values: (values, path) for values, path in selected}
        selected = [legacy[key] for key in sorted(legacy)]
    if max_datasets is not None:
        selected = selected[:max_datasets]
    return selected


def dataset_output_path(output_dir, dataset_dir):
    root_identity = hashlib.sha256(str(dataset_dir.resolve().parent).encode()).hexdigest()[:16]
    return output_dir / root_identity / dataset_dir.name


def write_summary(output_dir, rows, parameter_names=None):
    parameter_names = parameter_names or PARAMETER_NAMES
    fieldnames = [
        *parameter_names,
        "dataset_dir",
        "scan_root",
        "batch_id",
        "timing_version",
        "calibration_version",
        "reference_dataset_dir",
        "analyzed_at_utc",
        "scores_path",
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
        "gaussian_mixture_converged",
    ]
    summary_path = output_dir / "scan_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"批量扫描汇总：{summary_path}")


def run_dataset(
    position, total, parameter_values, dataset_dir, output_dir,
    reference_dataset_dir, analysis_script, forwarded_args, metadata=None,
    parameter_names=None,
):
    parameter_names = parameter_names or PARAMETER_NAMES
    dataset_output = dataset_output_path(output_dir, dataset_dir)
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
    row = dict(zip(parameter_names, parameter_values))
    row.update(dataset_dir=str(dataset_dir), status=status, message=message,
               scan_root=str(dataset_dir.parent),
               batch_id=(metadata or {}).get("batch_id", ""),
               timing_version=(metadata or {}).get("timing_version", ""),
               calibration_version=(metadata or {}).get("calibration_version", ""),
               reference_dataset_dir=reference_dataset_dir,
               analyzed_at_utc=datetime.now(timezone.utc).isoformat(),
               scores_path=str(dataset_output / "scores.json"))

    if return_code == 0:
        try:
            scores = json.loads((dataset_output / "scores.json").read_text(encoding="utf-8"))
            for key in (
                "initial_count", "good_count", "lost_count", "f1_like_count",
                "S_good", "loss_rate", "depump_rate", "S_purity", "S_fisher",
            ):
                row[key] = scores.get(key)
            mixture = scores.get("gaussian_mixture")
            row["gaussian_mixture_converged"] = mixture.get("converged") if isinstance(mixture, dict) else None
        except (OSError, json.JSONDecodeError) as error:
            row["status"] = "failed"
            row["message"] = f"无法读取 scores.json：{error}"

    provenance = {key: row[key] for key in (
        *parameter_names, "dataset_dir", "scan_root", "batch_id", "timing_version",
        "calibration_version", "reference_dataset_dir", "analyzed_at_utc", "scores_path", "status",
    )}
    (dataset_output / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    with PRINT_LOCK:
        print(f"{prefix} 结束：{row['status']}", flush=True)
    return position, row


def run():
    args, forwarded_args = parse_args()
    scan_roots = [Path(path).expanduser().resolve() for path in args.scan_root]
    output_dir = Path(args.output_dir).expanduser().resolve()
    analysis_script = Path(__file__).resolve().with_name("state_resolved_imaging.py")
    scan_config = load_config(Path(args.scan_config).expanduser().resolve())
    parameter_names = tuple(item["name"] for item in scan_config["parameters"])

    if args.workers <= 0:
        raise SystemExit("workers 必须是正整数。")
    if args.max_datasets is not None and args.max_datasets <= 0:
        raise SystemExit("max-datasets 必须是正整数。")
    for scan_root in scan_roots:
        if not scan_root.is_dir():
            raise SystemExit(f"扫描根目录不存在：{scan_root}")
    if not analysis_script.is_file():
        raise SystemExit(f"找不到分析脚本：{analysis_script}")

    datasets = discover_datasets(
        scan_roots,
        deduplicate=args.legacy_deduplicate,
        max_datasets=args.max_datasets,
        config=scan_config,
    )
    if not datasets:
        directory_count = len(scan_config.get("directory_parameters") or parameter_names)
        fixed = scan_config.get("fixed_parameters", {})
        fixed_text = f"，并满足固定参数 {fixed}" if fixed else ""
        raise SystemExit(
            f"扫描根目录下没有符合“{directory_count} 个数值参数以下划线连接，并以 __ 或 __n（n 为整数）结尾”格式的子目录{fixed_text}。"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    mode = "旧去重模式" if args.legacy_deduplicate else "保留重复实验"
    limit = f"，最多 {args.max_datasets} 组" if args.max_datasets is not None else ""
    print(f"本次扫描 {len(datasets)} 组数据（{mode}{limit}），并行任务数：{args.workers}", flush=True)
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
                args.reference_dataset_dir or str(dataset_dir),
                analysis_script,
                forwarded_args,
                {"batch_id": args.batch_id, "timing_version": args.timing_version,
                 "calibration_version": args.calibration_version},
                parameter_names,
            )
            for index, (parameter_values, dataset_dir) in enumerate(datasets, start=1)
        ]
        for future in as_completed(futures):
            position, row = future.result()
            rows[position - 1] = row

    write_summary(output_dir, rows, parameter_names)
    failed_count = sum(row["status"] == "failed" for row in rows)
    print(f"扫描结束：{len(datasets) - failed_count} 组完成，{failed_count} 组失败。")
    return 1 if failed_count else 0


if __name__ == "__main__":
    raise SystemExit(run())

