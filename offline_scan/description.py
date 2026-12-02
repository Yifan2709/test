"""Short aggregate-only descriptions of experimental scan distributions."""
from collections import defaultdict
from itertools import combinations

import numpy as np


TARGET_DEFINITIONS = {
    "S_total": "S_total=第三张仍留阱原子数/第一张初始筛选原子数，即1-loss_rate，表示最终占据比例。",
    "S_good": "S_good=第二张判亮且第三张仍留阱原子数/第一张初始筛选原子数；不等于末态F=2幸存率。",
    "S_purity": "S_purity=幸存者中第二张判亮的比例，即S_good/S_total（S_total>0）；不是独立的末态F=2测量。",
    "S_fisher": "S_fisher=对留阱原子的第二张F=2计数拟合双高斯后，|mean_f2-mean_f1|/sqrt(sigma_f1²+sigma_f2²)；无量纲，越大表示拟合峰越分离，但不是分类保真度，且只有双峰确有物理意义时才适合解释。",
}


def _values(rows, name):
    values = []
    for row in rows:
        value = row.get(name)
        if isinstance(value, (int, float)) and np.isfinite(value):
            values.append(float(value))
    return np.asarray(values, dtype=float)


def _number(value):
    return f"{value:.3g}"


def _distribution(values):
    if not values.size:
        return "无有效值"
    mean = float(np.mean(values))
    median = float(np.median(values))
    standard_deviation = float(np.std(values))
    first, third = np.quantile(values, [0.25, 0.75])
    text = (f"n={values.size}，均值{_number(mean)}，标准差{_number(standard_deviation)}，"
            f"中位数{_number(median)}，IQR[{_number(first)}, {_number(third)}]")
    if values.size < 3 or standard_deviation == 0:
        return text + "，分布无离散" if standard_deviation == 0 else text
    skewness = float(np.mean(((values - mean) / standard_deviation) ** 3))
    if skewness > 0.5:
        return text + "，分布右偏"
    if skewness < -0.5:
        return text + "，分布左偏"
    return text + "，偏态不明显"


def _repeat_spread(rows, target):
    groups = defaultdict(list)
    for row in rows:
        value = row.get(target)
        if isinstance(value, (int, float)) and np.isfinite(value):
            groups[row["setting_id"]].append(float(value))
    spreads = [np.std(values) for values in groups.values() if len(values) >= 2]
    if not spreads:
        return None
    return float(np.median(spreads)), float(np.max(spreads))


def _strongest_parameter_correlation(rows, names):
    complete = [row for row in rows if all(_values([row], name).size for name in names)]
    if len(complete) < 2:
        return None
    matrix = np.asarray([[float(row[name]) for name in names] for row in complete])
    strongest = None
    for first, second in combinations(range(len(names)), 2):
        x, y = matrix[:, first], matrix[:, second]
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        correlation = float(np.corrcoef(x, y)[0, 1])
        if np.isfinite(correlation) and (strongest is None or abs(correlation) > abs(strongest[2])):
            strongest = names[first], names[second], correlation
    return strongest


def _parameter_descriptions(config):
    descriptions = []
    for parameter in config["parameters"]:
        unit = str(parameter.get("unit") or "单位未明确")
        if unit.startswith("请"):
            unit = "单位未明确"
        descriptions.append(f"{parameter['name']}={parameter.get('label', parameter['name'])}（{unit}）")
    return "；".join(descriptions)


def describe_data(rows, audit, config):
    settings = {row["setting_id"] for row in rows}
    repeated = sum(sum(row["setting_id"] == setting for row in rows) > 1 for setting in settings)
    invalid = len(audit.get("invalid_rows", []))
    lines = [
        f"有效实验{len(rows)}组，共{len(settings)}种参数设置，其中{repeated}种设置有重复；"
        f"输入时排除{invalid}组。以下仅为聚合统计，不含逐组原始记录。"
    ]
    fixed = [p["name"] for p in config["parameters"] if np.ptp(_values(rows, p["name"])) == 0]
    if fixed:
        lines.append("固定参数：" + "、".join(fixed) + "；其余参数有变化。")
    for target in config["targets"]:
        lines.append(f"{target['name']}：{_distribution(_values(rows, target['name']))}。")
    repeats = []
    for target in config["targets"]:
        spread = _repeat_spread(rows, target["name"])
        if spread is not None:
            repeats.append(f"{target['name']}中位数{_number(spread[0])}/最大{_number(spread[1])}")
    if repeats:
        lines.append("同参数重复实验的组内标准差（中位数/最大）：" + "；".join(repeats) + "。")
    else:
        lines.append("没有可用于估计组内波动的同参数重复实验。")
    strongest = _strongest_parameter_correlation(rows, [p["name"] for p in config["parameters"]])
    if strongest is not None:
        lines.append(f"最强参数采样相关：{strongest[0]} 与 {strongest[1]}，r={_number(strongest[2])}；"
                     "仅表示共同采样，不表示物理作用。")
    fisher_excluded = sum(item.get("target") == "S_fisher" for item in audit.get("target_exclusions", []))
    unknown = int(audit.get("unknown_fisher_convergence", 0))
    if fisher_excluded or unknown:
        lines.append(f"S_fisher拟合状态：明确未收敛并排除{fisher_excluded}组，收敛状态未知{unknown}组。")
    return "\n".join(lines)
