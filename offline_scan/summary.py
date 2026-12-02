"""Concise, self-contained Chinese summaries of completed scan analyses."""
from collections import defaultdict

import numpy as np

from offline_scan.description import (
    TARGET_DEFINITIONS,
    _number,
    _parameter_descriptions,
    _strongest_parameter_correlation,
)


MODEL_LABELS = {
    "mean_baseline": "均值基准",
    "quadratic_ridge": "二次Ridge",
    "random_forest": "随机森林",
}


def _selected_validation(models, target):
    records = [r for r in models.get("validation", []) if r.get("target") == target]
    selected = [r for r in records if r.get("selected_exploratory")]
    if selected:
        return selected[0]
    finite = [r for r in records if isinstance(r.get("mse"), (int, float)) and np.isfinite(r["mse"])]
    return min(finite, key=lambda r: r["mse"]) if finite else None


def _effect_text(diagnostics, target, parameter):
    segments = defaultdict(list)
    for record in diagnostics.get("effects", []):
        if (record.get("target") == target and record.get("parameter") == parameter
                and record.get("supported") and isinstance(record.get("local_change"), (int, float))):
            segments[record.get("segment", 0)].append(record)
    if not segments:
        return ""
    changes = {segment: sum(r["local_change"] for r in records) for segment, records in segments.items()}
    change = changes[max(changes, key=lambda segment: abs(changes[segment]))]
    return f"，最大支持区段累计响应{change:+.3g}"


def _parameter_findings(models, diagnostics, target, model):
    records = [r for r in models.get("importance", [])
               if r.get("target") == target and r.get("model") == model
               and isinstance(r.get("delta_mse"), (int, float)) and np.isfinite(r["delta_mse"])]
    positive = [r for r in records if r["delta_mse"] > 0]
    positive.sort(key=lambda r: r["delta_mse"], reverse=True)
    if not positive:
        return "没有参数显示稳定的正预测增益"
    total = sum(r["delta_mse"] for r in positive)
    findings = []
    for record in positive[:3]:
        parameter = record["parameter"]
        share = 100 * record["delta_mse"] / total
        effect = _effect_text(diagnostics, target, parameter)
        findings.append(f"{parameter}（ΔMSE={_number(record['delta_mse'])}，相对重要性{share:.0f}%{effect}）")
    return "；".join(findings)


def _interaction_text(diagnostics, target):
    records = [r for r in diagnostics.get("interaction_summary", [])
               if r.get("target") == target and r.get("status") == "exploratory_model_interaction"
               and isinstance(r.get("interaction_rms"), (int, float)) and np.isfinite(r["interaction_rms"])]
    if not records:
        return ""
    record = max(records, key=lambda r: r["interaction_rms"])
    return (f" 耦合候选主要为{record['parameter_a']}×{record['parameter_b']}"
            f"（interaction_rms={_number(record['interaction_rms'])}），表示非加性模型响应。")


def _sampling_text(rows, config):
    names = [p["name"] for p in config["parameters"]]
    correlations = []
    for record in _all_parameter_correlations(rows, names):
        if abs(record[2]) >= 0.5:
            correlations.append(record)
    if not correlations:
        strongest = _strongest_parameter_correlation(rows, names)
        if strongest is None:
            return ""
        correlations = [strongest]
    correlations.sort(key=lambda item: abs(item[2]), reverse=True)
    text = "；".join(f"{a}—{b}:r={_number(value)}" for a, b, value in correlations[:4])
    return "参数采样相关（不是物理作用）：" + text + "。"


def _all_parameter_correlations(rows, names):
    complete = [row for row in rows if all(isinstance(row.get(name), (int, float)) and np.isfinite(row[name]) for name in names)]
    if len(complete) < 2:
        return []
    matrix = np.asarray([[float(row[name]) for name in names] for row in complete])
    records = []
    for first in range(len(names)):
        for second in range(first + 1, len(names)):
            x, y = matrix[:, first], matrix[:, second]
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            correlation = float(np.corrcoef(x, y)[0, 1])
            if np.isfinite(correlation):
                records.append((names[first], names[second], correlation))
    return records


def summarize_analysis(rows, audit, config, models, diagnostics):
    lines = [
        "实验扫描分析摘要：本材料概括控制参数与评分的观测及模型关联，用于辅助比较实验与Monte Carlo；不作因果证明。",
        "实验背景：每组采集包含三张图像，第一张筛选初始原子，第二张测量F=2相关荧光计数，第三张判断是否仍留阱；每组是一条采集记录，不是单个原子。",
    ]
    for target in config["targets"]:
        name = target["name"]
        lines.append(TARGET_DEFINITIONS.get(name, f"{name}={target.get('label', name)}。"))
    lines.append("扫描参数：" + _parameter_descriptions(config) + "。")
    lines.append(f"数据概况：有效实验{len(rows)}组，共{len({row['setting_id'] for row in rows})}种参数设置；"
                 f"输入排除{len(audit.get('invalid_rows', []))}组，不含逐组路径、参数组合或评分。")
    sampling = _sampling_text(rows, config)
    if sampling:
        lines.append(sampling)
    lines.append("读法：ΔMSE是打乱该参数后留出预测误差的增加量；相对重要性只在同一评分的正ΔMSE中归一化。"
                 "累计响应与interaction_rms使用评分自身单位，均是模型关联，不是独立物理效应。")
    for target in config["targets"]:
        name = target["name"]
        validation = _selected_validation(models, name)
        if validation is None:
            lines.append(f"{name}：没有可用的留出验证，不解释参数关系。")
            continue
        model = validation.get("model")
        skill = validation.get("baseline_skill")
        mse, mae = validation.get("mse"), validation.get("mae")
        quality = f"模型={MODEL_LABELS.get(model, model)}，MSE={_number(mse)}，MAE={_number(mae)}"
        if isinstance(skill, (int, float)) and np.isfinite(skill):
            quality += f"，较均值基准的MSE降低{100 * skill:.0f}%"
        if model == "mean_baseline" or not isinstance(skill, (int, float)) or skill <= 0:
            lines.append(f"{name}：{quality}。未显示可靠预测增益，不解释参数重要性或耦合。")
            continue
        findings = _parameter_findings(models, diagnostics, name, model)
        lines.append(f"{name}：{quality}。主要预测关联：{findings}。{_interaction_text(diagnostics, name)}")
    lines.append("结论边界：相关参数会共享或掩盖重要性；响应幅度取决于数据覆盖和参考条件。"
                 "与Monte Carlo比较时应使用相同评分定义和统计口径，不把本摘要当作新实验验证。")
    return "\n".join(lines)
