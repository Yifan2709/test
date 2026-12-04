#!/usr/bin/env python3
import argparse
import copy
import math
import shlex
import subprocess
import sys
from pathlib import Path

from offline_scan.io import load_config, load_data, write_json
from offline_scan.score_table import write_score_tables


ALIASES = {"horizontal_compensation_filed": "horizontal_compensation_field"}


def parse_args():
    parser = argparse.ArgumentParser(description="按 Filelist.list 分别扫描任意数量的参数，并只生成可排序表格报告。")
    parser.add_argument("--filelist", help="扫描清单；每行：目录 -param=N -params='a,b,c'")
    parser.add_argument("--output-dir", default="output", help="各条扫描和表格报告的输出根目录")
    parser.add_argument("--scan-config", default=str(Path(__file__).with_name("analysis_config.json")),
                        help="提供已知参数标签、单位和默认分析字段的基础配置")
    parser.add_argument("--fixed-param", action="append", default=[], help="固定条件，例如 frequency=8.1；可重复")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--report-only", action="store_true", help="不重跑扫描，仅从现有清单输出重建表格")
    return parser.parse_known_args()


def parse_fixed(values):
    result = {}
    for item in values:
        if "=" not in item:
            raise ValueError(f"固定参数必须写成 name=value：{item}")
        name, raw = item.rsplit("=", 1)
        name = ALIASES.get(name.strip(), name.strip())
        try:
            value = float(raw)
        except ValueError as error:
            raise ValueError(f"固定参数值不是数值：{item}") from error
        if not name or not math.isfinite(value):
            raise ValueError(f"固定参数无效：{item}")
        if name in result and result[name] != value:
            raise ValueError(f"固定参数重复且冲突：{name}")
        result[name] = value
    return result


def parse_filelist(path):
    source = Path(path).expanduser().resolve()
    entries = []
    with source.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            tokens = shlex.split(line, comments=True)
            if not tokens:
                continue
            count = None
            names = None
            for token in tokens[1:]:
                if token.startswith("-param="):
                    count = int(token.split("=", 1)[1])
                elif token.startswith("-params="):
                    names = [name.strip() for name in token.split("=", 1)[1].split(",") if name.strip()]
                else:
                    raise ValueError(f"{source}:{line_number} 无法识别选项：{token}")
            if names is None:
                raise ValueError(f"{source}:{line_number} 缺少 -params=...")
            names = [ALIASES.get(name, name) for name in names]
            if count is None or count <= 0 or count != len(names) or len(set(names)) != len(names):
                raise ValueError(f"{source}:{line_number} 的参数数量、名称列表或唯一性不正确")
            root = Path(tokens[0]).expanduser()
            if not root.is_absolute():
                root = source.parent / root
            entries.append({"root": root.resolve(), "names": names, "line": line_number})
    if not entries:
        raise ValueError(f"扫描清单为空：{source}")
    return entries


def entry_config(base, names, fixed):
    known = {p["name"]: p for p in base["parameters"]}
    ordered = names + [name for name in fixed if name not in names]
    parameters = []
    for name in ordered:
        parameter = copy.deepcopy(known.get(name, {
            "name": name, "label": name.replace("_", " "), "unit": "未标定控制单位",
        }))
        parameters.append(parameter)
    config = copy.deepcopy(base)
    config["parameters"] = parameters
    config["directory_parameters"] = names
    config["fixed_parameters"] = fixed
    return config


def collect_report(output, manifest, base):
    rows = []
    parameters = []
    for entry in manifest["entries"]:
        config_path = Path(entry["config"])
        summary = Path(entry["output"]) / "scan_summary.csv"
        if not summary.is_file():
            continue
        config = load_config(config_path)
        loaded, _ = load_data([summary], [], config)
        rows.extend(loaded)
        for parameter in config["parameters"]:
            if parameter["name"] not in {p["name"] for p in parameters}:
                parameters.append(parameter)
    if not rows:
        raise ValueError("清单扫描没有可用于报告的有效实验记录。")
    config = copy.deepcopy(base)
    config["parameters"] = parameters
    path = write_score_tables(rows, config, output)
    print(f"Filelist 表格报告：{path}")
    return len(rows)


def main():
    args, forwarded = parse_args()
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    base = load_config(Path(args.scan_config).expanduser().resolve())
    manifest_path = output / "filelist_manifest.json"
    if args.report_only:
        if not manifest_path.is_file():
            raise ValueError(f"找不到已有清单记录：{manifest_path}")
        import json
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        count = collect_report(output, manifest, base)
        print(f"表格重建完成：{count} 组有效实验。")
        return 0
    if not args.filelist:
        raise ValueError("必须提供 --filelist。")
    if args.workers <= 0:
        raise ValueError("workers 必须是正整数。")
    fixed = parse_fixed(args.fixed_param)
    entries = parse_filelist(args.filelist)
    manifest = {"filelist": str(Path(args.filelist).expanduser().resolve()), "entries": []}
    for index, entry in enumerate(entries, start=1):
        entry_output = output / f"entry_{index:03d}"
        entry_output.mkdir(parents=True, exist_ok=True)
        config = entry_config(base, entry["names"], fixed)
        config_path = entry_output / "scan_config.json"
        write_json(config_path, config)
        load_config(config_path)
        record = {"root": str(entry["root"]), "line": entry["line"],
                  "config": str(config_path), "output": str(entry_output), "status": "running"}
        manifest["entries"].append(record)
        write_json(manifest_path, manifest)
        command = [sys.executable, "-u", str(Path(__file__).with_name("scan_state_resolved.py")),
                   "--scan-root", str(entry["root"]), "--output-dir", str(entry_output),
                   "--scan-config", str(config_path), "--workers", str(args.workers), *forwarded]
        print(f"清单第 {entry['line']} 行：{entry['root']}，目录参数 {len(entry['names'])} 个", flush=True)
        result = subprocess.run(command, check=False)
        record["status"] = "completed" if result.returncode == 0 else "failed"
        record["return_code"] = result.returncode
        write_json(manifest_path, manifest)
    count = collect_report(output, manifest, base)
    failed = sum(entry["status"] != "completed" for entry in manifest["entries"])
    print(f"清单处理结束：{len(entries) - failed} 条成功，{failed} 条失败；报告纳入 {count} 组有效实验。")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as error:
        print(f"清单扫描未完成：{error}", file=sys.stderr)
        raise SystemExit(2)
