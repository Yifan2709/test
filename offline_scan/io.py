"""Local CSV/JSON ingestion. This module never reads images or uses the network."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re


def load_config(path):
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError("配置顶层必须是 JSON object。")

    def get(dotted):
        value = config
        for name in dotted.split("."):
            if not isinstance(value, dict) or name not in value:
                raise ValueError(f"配置缺少字段：{dotted}")
            value = value[name]
        return value

    def numeric(dotted, minimum=None, maximum=None, integer=False, strict_min=False):
        value = get(dotted)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"配置 {dotted} 必须是有限数值。")
        if integer and not isinstance(value, int):
            raise ValueError(f"配置 {dotted} 必须是整数。")
        if minimum is not None and (value <= minimum if strict_min else value < minimum):
            raise ValueError(f"配置 {dotted} 低于允许范围。")
        if maximum is not None and value > maximum:
            raise ValueError(f"配置 {dotted} 超出允许范围。")

    for section in ("parameters", "targets"):
        entries = get(section)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"配置 {section} 必须是非空列表。")
        names = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not entry["name"].strip():
                raise ValueError(f"配置 {section} 每项必须有非空 name。")
            names.append(entry["name"])
        if len(set(names)) != len(names):
            raise ValueError(f"配置 {section} 的 name 不得重复。")
    parameter_names = {entry["name"] for entry in config["parameters"]}
    directory_parameters = config.get("directory_parameters")
    if directory_parameters is not None:
        if (not isinstance(directory_parameters, list) or not directory_parameters
                or any(not isinstance(name, str) or not name.strip() for name in directory_parameters)
                or len(set(directory_parameters)) != len(directory_parameters)
                or not set(directory_parameters).issubset(parameter_names)):
            raise ValueError("配置 directory_parameters 必须是 parameters 中非空、不重复的名称子集。")
    fixed_parameters = config.get("fixed_parameters", {})
    if not isinstance(fixed_parameters, dict) or not set(fixed_parameters).issubset(parameter_names):
        raise ValueError("配置 fixed_parameters 必须是由 parameters 中名称组成的数值字典。")
    for name, value in fixed_parameters.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"固定参数 {name} 必须是有限数值。")
    for target in config["targets"]:
        bounds = target.get("range")
        if not isinstance(bounds, list) or len(bounds) != 2 or any(
                v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)) for v in bounds):
            raise ValueError(f"配置 targets.{target['name']}.range 必须是两个有限数值或 null。")
        if all(v is not None for v in bounds) and bounds[0] > bounds[1]:
            raise ValueError(f"配置 targets.{target['name']}.range 上下界颠倒。")
    for dotted, minimum in {
        "seed": 0, "validation.folds": 2, "validation.min_samples": 2,
        "validation.min_groups": 2, "forest.n_estimators": 1, "forest.min_samples_leaf": 1,
        "importance_repeats": 0, "effects.bins": 2, "effects.bootstrap_repeats": 0,
        "effects.min_bin_count": 1, "effects.min_pairs": 1, "interactions.top_pairs": 1,
        "interactions.bins": 2, "interactions.min_cell_count": 1, "suggestions.count": 1,
        "plots.dpi": 1,
    }.items():
        numeric(dotted, minimum=minimum, integer=True)
    for dotted in ("io.rate_tolerance", "io.count_tolerance", "effects.match_tolerance"):
        numeric(dotted, minimum=0)
    for dotted in ("forest.max_features", "effects.min_target_difference"):
        numeric(dotted, minimum=0, strict_min=True)
    for dotted in ("effects.support_quantile", "effects.max_correlated", "suggestions.min_prediction_skill"):
        numeric(dotted, minimum=0, maximum=1)
    numeric("forest.max_features", maximum=1)
    if "n_jobs" in config["forest"]:
        numeric("forest.n_jobs", integer=True)
        if config["forest"]["n_jobs"] == 0:
            raise ValueError("配置 forest.n_jobs 不得为零。")
    alphas = get("ridge_alphas")
    if not isinstance(alphas, list) or not alphas or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in alphas):
        raise ValueError("配置 ridge_alphas 必须是非空的正数列表。")
    quantiles = get("effects.bootstrap_quantiles")
    if not isinstance(quantiles, list) or len(quantiles) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in quantiles) or not 0 <= quantiles[0] < quantiles[1] <= 1:
        raise ValueError("配置 effects.bootstrap_quantiles 必须满足 0 <= low < high <= 1。")
    batch_columns = get("metadata.batch_columns")
    if not isinstance(batch_columns, list) or any(not isinstance(v, str) or not v.strip() for v in batch_columns):
        raise ValueError("配置 metadata.batch_columns 必须是非空列名组成的列表。")
    return config


def _finite(value):
    if value is None or str(value).strip().lower() in ("", "none", "null", "nan"):
        return None
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def _canonical(path, relative_to=None):
    path = Path(path).expanduser()
    if not path.is_absolute() and relative_to is not None:
        path = Path(relative_to) / path
    return str(path.resolve())


def parameter_values_from_directory(name, config):
    """Only parse the original complete numeric directory convention, no guesses."""
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    names = config.get("directory_parameters") or [p["name"] for p in config["parameters"]]
    pattern = r"^(?P<parameters>" + "_".join([number] * len(names)) + r")__(?:\d+)?$"
    match = re.fullmatch(pattern, name)
    if not match:
        return None
    values = [float(value) for value in match.group("parameters").split("_")]
    result = dict(zip(names, values))
    for name, value in config.get("fixed_parameters", {}).items():
        if name in result and result[name] != value:
            return None
        result[name] = value
    return result


def _json_clean(value):
    if isinstance(value, dict):
        return {str(k): _json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(v) for v in value]
    if hasattr(value, "tolist"):
        return _json_clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_clean(obj), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = list(records)
    fieldnames = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
        for row in records:
            writer.writerow({k: json.dumps(_json_clean(v), ensure_ascii=False)
                             if isinstance(v, (dict, list, tuple)) else _json_clean(v)
                             for k, v in row.items()})


def _metadata(paths):
    result = {}
    for item in paths or []:
        path = Path(item).expanduser().resolve()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if "dataset_dir" not in (reader.fieldnames or []):
                raise ValueError(f"metadata CSV 必须包含 dataset_dir：{path}")
            for line, row in enumerate(reader, start=2):
                if not row.get("dataset_dir", "").strip():
                    raise ValueError(f"metadata dataset_dir 为空：{path}:{line}")
                identity = _canonical(row["dataset_dir"], path.parent)
                supplied = {k: v.strip() for k, v in row.items()
                            if k and k != "dataset_dir" and v is not None and v.strip()}
                previous = result.setdefault(identity, {})
                conflicts = [key for key in supplied if key in previous and previous[key] != supplied[key]]
                if conflicts:
                    raise ValueError(f"metadata identity conflict：{identity}: {conflicts}")
                previous.update(supplied)
    return result


def _read_json_object(path):
    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("JSON 顶层必须是 object")
    return value


def _mixture_convergence(raw):
    """Only explicit booleans establish convergence; absent legacy metadata is unknown."""
    mixture = raw.get("gaussian_mixture")
    if isinstance(mixture, str):
        try:
            mixture = json.loads(mixture)
        except ValueError:
            mixture = None
    values = [raw.get("gaussian_mixture_converged")]
    if isinstance(mixture, dict):
        values.append(mixture.get("converged"))
    parsed = [str(value).strip().lower() for value in values if value is not None]
    if "false" in parsed:
        return False
    return True if "true" in parsed else None


def _normalise(raw, source, config):
    row = dict(raw)
    row["source"] = source
    row["status"] = str(row.get("status") or "completed")
    if row["status"] != "completed":
        raise ValueError("status is not completed")
    names = [p["name"] for p in config["parameters"]]
    for name in names:
        value = _finite(row.get(name))
        if value is None:
            raise ValueError(f"参数缺失或非有限数值：{name}")
        row[name] = 0.0 if value == 0 else value
    tol = config["io"]["rate_tolerance"]
    ctol = config["io"]["count_tolerance"]
    for name in ("initial_count", "good_count", "lost_count", "f1_like_count", "retained_count"):
        raw_value = row.get(name)
        value = _finite(raw_value)
        if value is None:
            if raw_value is not None and str(raw_value).strip().lower() not in ("", "none", "null", "nan"):
                raise ValueError(f"计数无效：{name}")
            row[name] = None
        elif value < 0 or abs(value-round(value)) > ctol:
            raise ValueError(f"计数必须为非负整数：{name}")
        else:
            row[name] = int(round(value))
    n = row["initial_count"]
    if n is not None and n <= 0:
        raise ValueError("initial_count 必须大于零")
    convergence = _mixture_convergence(row)
    row["fisher_fit_status"] = "not_converged" if convergence is False else "converged" if convergence else "unknown"
    if convergence is False:
        row["S_fisher"] = None
    numeric_scores = set(t["name"] for t in config["targets"])
    numeric_scores.update(("S_good", "S_purity", "S_fisher", "S_total", "loss_rate", "depump_rate"))
    for name in numeric_scores:
        original = row.get(name)
        row[name] = _finite(original)
        if row[name] is None and original is not None and str(original).strip().lower() not in ("", "none", "null", "nan"):
            raise ValueError(f"评分无效：{name}")

    def set_checked(name, value):
        previous = row.get(name)
        if previous is not None and (value is None or not math.isclose(previous, value, rel_tol=tol, abs_tol=tol)):
            raise ValueError(f"计数与评分/比例不一致：{name}")
        row[name] = value

    count_names = ("good_count", "lost_count", "f1_like_count")
    if n is not None:
        for name in (*count_names, "retained_count"):
            if row[name] is not None and row[name] > n:
                raise ValueError(f"{name} 大于 initial_count")
        if all(row[name] is not None for name in count_names):
            if sum(row[name] for name in count_names) != n:
                raise ValueError("good_count + lost_count + f1_like_count != initial_count")
        for count, score in (("good_count", "S_good"), ("lost_count", "loss_rate"), ("f1_like_count", "depump_rate")):
            if row[count] is not None:
                set_checked(score, row[count] / n)
        if row["lost_count"] is not None:
            retained = n - row["lost_count"]
            if row["retained_count"] is not None and row["retained_count"] != retained:
                raise ValueError("retained_count 与 initial_count-lost_count 不一致")
            row["retained_count"] = retained
    if row["good_count"] is not None and row["f1_like_count"] is not None:
        retained = row["good_count"] + row["f1_like_count"]
        if row["retained_count"] is not None and row["retained_count"] != retained:
            raise ValueError("retained_count 与 good_count+f1_like_count 不一致")
        row["retained_count"] = retained
    if n is not None and row["retained_count"] is not None:
        if row["retained_count"] > n:
            raise ValueError("retained_count 大于 initial_count")
        set_checked("S_total", row["retained_count"] / n)
    if row["loss_rate"] is not None:
        set_checked("S_total", 1 - row["loss_rate"])
    if row["S_total"] is not None and row["S_good"] is not None:
        if row["S_good"] > row["S_total"] + tol:
            raise ValueError("S_good 大于 S_total")
        set_checked("S_purity", row["S_good"] / row["S_total"] if row["S_total"] > 0 else None)
    if all(row[name] is not None for name in ("S_good", "loss_rate", "depump_rate")):
        if not math.isclose(row["S_good"] + row["loss_rate"] + row["depump_rate"], 1, abs_tol=tol):
            raise ValueError("S_good + loss_rate + depump_rate != 1")
    ranges = {t["name"]: t["range"] for t in config["targets"]}
    ranges.update({"loss_rate": [0, 1], "depump_rate": [0, 1]})
    for name, bounds in ranges.items():
        value = row.get(name)
        if value is not None and ((bounds[0] is not None and value < bounds[0]) or
                                  (bounds[1] is not None and value > bounds[1])):
            raise ValueError(f"评分超出定义范围：{name}")
    if not any(row.get(t["name"]) is not None for t in config["targets"]):
        raise ValueError("所有目标评分均缺失")
    row["setting_id"] = hashlib.sha256(json.dumps([row[name] for name in names], separators=(",", ":")).encode()).hexdigest()[:16]
    row["batch_id"] = str(row.get("batch_id") or "")
    row["dataset_dir"] = str(row.get("dataset_dir") or "")
    row["row_id"] = hashlib.sha256(source.encode()).hexdigest()[:16]
    return row


def load_data(summary_paths, results_roots, config, metadata_paths=None):
    """Return valid rows and an audit; retain all different acquisition identities.

    Summary paths and results roots may be used together. A referenced scores.json
    enriches the CSV row, and is skipped if found again through recursive discovery.
    Legacy already-deduplicated summaries cannot reconstruct removed acquisitions.
    """
    meta = _metadata(metadata_paths)
    audit = {"input_records": 0, "valid_rows": 0, "invalid_rows": [],
             "duplicate_sources": [], "warnings": [], "missing_counts": 0,
             "metadata_rows": len(meta), "missing_batches": 0,
             "target_exclusions": [], "unknown_fisher_convergence": 0}
    rows = []
    seen = {}
    seen_scores = set()
    params = [p["name"] for p in config["parameters"]]

    def add(raw, source, base, scores_path=None):
        audit["input_records"] += 1
        try:
            if raw.get("dataset_dir"):
                raw["dataset_dir"] = _canonical(raw["dataset_dir"], base)
            identity = raw.get("dataset_dir") or str(scores_path or source)
            if identity in meta:
                for key, value in meta[identity].items():
                    previous = raw.get(key)
                    equivalent = previous == value or (_finite(previous) is not None and _finite(previous) == _finite(value))
                    if previous not in (None, "") and not equivalent:
                        raise ValueError(f"metadata 与输入冲突：{key}")
                    raw[key] = value
            if _mixture_convergence(raw) is False:
                audit["target_exclusions"].append({"source": source, "target": "S_fisher",
                    "reason": "gaussian_mixture.converged=false；仅排除此拟合分离度，其他目标仍按各自规则检查。"})
            row = _normalise(raw, source, config)
            row["row_id"] = hashlib.sha256(identity.encode()).hexdigest()[:16]
            if scores_path:
                row["scores_path"] = str(scores_path)
            if identity in seen:
                previous = seen[identity]
                check_keys = params + [t["name"] for t in config["targets"]] + [
                    "initial_count", "good_count", "lost_count", "f1_like_count", "retained_count",
                    "batch_id", "timing_version", "calibration_version",
                ]
                conflicting = [key for key in check_keys if row.get(key) not in (None, "") and previous.get(key) not in (None, "") and row.get(key) != previous.get(key)]
                if conflicting:
                    raise ValueError(f"同一数据源的重复记录冲突：{conflicting}")
                previous.update({key: value for key, value in row.items()
                                 if previous.get(key) in (None, "") and value not in (None, "")})
                if "not_converged" in (previous["fisher_fit_status"], row["fisher_fit_status"]):
                    previous["fisher_fit_status"] = "not_converged"
                    previous["S_fisher"] = None
                elif row["fisher_fit_status"] == "converged":
                    previous["fisher_fit_status"] = "converged"
                audit["duplicate_sources"].append({"source": source, "kept_source": previous["source"]})
                return
            seen[identity] = row
            rows.append(row)
            if scores_path:
                seen_scores.add(str(scores_path))
        except (ValueError, TypeError, KeyError) as error:
            audit["invalid_rows"].append({"source": source, "reason": str(error)})

    for item in summary_paths or []:
        path = Path(item).expanduser().resolve()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            missing = set(params) - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"CSV 缺少参数列：{sorted(missing)}: {path}")
            for line, raw in enumerate(reader, start=2):
                source = f"{path}:{line}"
                score_path = None
                if raw.get("scores_path"):
                    score_path = Path(_canonical(raw["scores_path"], path.parent))
                elif raw.get("dataset_dir"):
                    candidate = path.parent / Path(raw["dataset_dir"]).name / "scores.json"
                    if candidate.is_file():
                        score_path = candidate.resolve()
                if score_path is not None and score_path.is_file():
                    try:
                        scores = _read_json_object(score_path)
                        numeric_keys = params + [t["name"] for t in config["targets"]] + [
                            "initial_count", "good_count", "lost_count", "f1_like_count",
                            "loss_rate", "depump_rate",
                        ]
                        if _mixture_convergence(raw) is False or _mixture_convergence(scores) is False:
                            numeric_keys = [key for key in numeric_keys if key != "S_fisher"]
                        conflicts = [key for key in numeric_keys
                                     if _finite(raw.get(key)) is not None and _finite(scores.get(key)) is not None
                                     and not math.isclose(_finite(raw[key]), _finite(scores[key]),
                                                          rel_tol=config["io"]["rate_tolerance"],
                                                          abs_tol=config["io"]["rate_tolerance"])]
                        if conflicts:
                            audit["input_records"] += 1
                            audit["invalid_rows"].append({"source": source, "reason": f"CSV 与 scores.json 冲突：{conflicts}"})
                            seen_scores.add(str(score_path))
                            continue
                        # Complement missing summary fields, preserving the full legacy payload.
                        merged = dict(scores)
                        merged.update({k: v for k, v in raw.items() if v not in (None, "")})
                        raw = merged
                    except (OSError, ValueError) as error:
                        audit["warnings"].append(f"无法补充 scores.json：{score_path}: {error}")
                elif score_path is not None:
                    audit["warnings"].append(f"scores_path 不存在，继续使用 CSV：{score_path}")
                add(raw, source, path.parent, score_path)

    for item in results_roots or []:
        root = Path(item).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"结果目录不存在：{root}")
        for score_path in sorted(root.rglob("scores.json")):
            score_path = score_path.resolve()
            if str(score_path) in seen_scores:
                audit["duplicate_sources"].append({"source": str(score_path), "reason": "already read via summary"})
                continue
            try:
                raw = _read_json_object(score_path)
                provenance_path = score_path.parent / "provenance.json"
                if provenance_path.is_file():
                    provenance = _read_json_object(provenance_path)
                    raw.update(provenance)
                directory_params = parameter_values_from_directory(score_path.parent.name, config)
                if directory_params:
                    for key, value in directory_params.items():
                        raw.setdefault(key, value)
                raw.setdefault("dataset_dir", str(score_path.parent))
                raw.setdefault("status", "completed")
                add(raw, str(score_path), score_path.parent, score_path)
            except (OSError, ValueError, TypeError) as error:
                audit["input_records"] += 1
                audit["invalid_rows"].append({"source": str(score_path), "reason": str(error)})

    audit["valid_rows"] = len(rows)
    audit["missing_counts"] = sum(row["initial_count"] is None for row in rows)
    audit["missing_batches"] = sum(not row["batch_id"] for row in rows)
    audit["unique_settings"] = len(set(row["setting_id"] for row in rows))
    audit["unknown_fisher_convergence"] = sum(row["fisher_fit_status"] == "unknown" and row["S_fisher"] is not None for row in rows)
    if audit["target_exclusions"]:
        audit["warnings"].append("存在两高斯拟合明确未收敛的记录：已仅排除对应 S_fisher；其他目标仍可使用。")
    if audit["unknown_fisher_convergence"]:
        audit["warnings"].append("部分 S_fisher 缺少拟合收敛状态，标记为 unknown；保留作探索，但不能声称这些拟合已收敛。")
    if audit["missing_counts"]:
        audit["warnings"].append("部分记录缺少 initial_count：保留评分，但无法估计原子计数统计误差。")
    if audit["missing_batches"]:
        audit["warnings"].append("部分记录缺少 batch_id：不能据目录顺序推断时间漂移；请补 metadata CSV。")
    if summary_paths:
        audit["warnings"].append("旧 scan_summary.csv 中已经被覆盖的重复实验无法自动恢复；可另提供保留的 scores.json 目录或重新离线汇总。")
    return rows, audit
