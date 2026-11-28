#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scan_state_resolved import PARAMETER_NAMES


SCORE_NAMES = ("S_good", "S_purity", "S_fisher")


def parse_args():
    parser = argparse.ArgumentParser(
        description="分析八个扫描参数与 S_good、S_purity、S_fisher 的相关性及回归关系。"
    )
    parser.add_argument("--summary", required=True, help="scan_summary.csv 路径")
    parser.add_argument("--output-dir", help="默认写入 summary 所在目录")
    return parser.parse_args()


def finite_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def finite_or_none(value):
    value = float(value)
    return value if np.isfinite(value) else None


def r_squared(y, prediction):
    total_variance = float(np.sum((y - y.mean()) ** 2))
    if total_variance == 0:
        return None
    return 1.0 - float(np.sum((y - prediction) ** 2)) / total_variance


def standardize_parameters(parameters, parameter_names):
    means = parameters.mean(axis=0)
    scales = parameters.std(axis=0)
    varying = scales > 0
    fixed = {
        name: float(means[index])
        for index, name in enumerate(parameter_names)
        if not varying[index]
    }
    return means[varying], scales[varying], varying, fixed


def fit_linear(parameters, scores, names):
    means, scales, varying, fixed = standardize_parameters(parameters, names)
    if not np.any(varying):
        return None
    standardized = (parameters[:, varying] - means) / scales
    design = np.column_stack([np.ones(scores.size), standardized])
    coefficients = np.linalg.lstsq(design, scores, rcond=None)[0]
    prediction = design @ coefficients
    varying_names = np.asarray(names)[varying]
    return {
        "intercept": float(coefficients[0]),
        "standardized_coefficients": {
            name: float(value)
            for name, value in zip(varying_names, coefficients[1:])
        },
        "r_squared": r_squared(scores, prediction),
        "fixed_parameters": fixed,
    }


def quadratic_features(standardized):
    sample_count, parameter_count = standardized.shape
    columns = [np.ones(sample_count)]
    names = ["intercept"]
    for index in range(parameter_count):
        columns.append(standardized[:, index])
        names.append(f"z_{index}")
    for index in range(parameter_count):
        columns.append(standardized[:, index] ** 2)
        names.append(f"z_{index}^2")
    for first in range(parameter_count):
        for second in range(first + 1, parameter_count):
            columns.append(standardized[:, first] * standardized[:, second])
            names.append(f"z_{first}*z_{second}")
    return np.column_stack(columns), names


def fit_quadratic(parameters, scores, names):
    means, scales, varying, fixed = standardize_parameters(parameters, names)
    varying_names = np.asarray(names)[varying].tolist()
    parameter_count = int(np.count_nonzero(varying))
    if parameter_count == 0:
        return None
    standardized = (parameters[:, varying] - means) / scales
    design, feature_names = quadratic_features(standardized)
    minimum_samples = design.shape[1] + 5
    if scores.size < minimum_samples:
        return {
            "status": "insufficient_samples",
            "sample_count": int(scores.size),
            "minimum_samples": int(minimum_samples),
            "feature_count": int(design.shape[1]),
        }

    coefficients = np.linalg.lstsq(design, scores, rcond=None)[0]
    prediction = design @ coefficients
    linear = coefficients[1:1 + parameter_count]
    quadratic = coefficients[1 + parameter_count:1 + 2 * parameter_count]
    hessian = np.zeros((parameter_count, parameter_count))
    hessian[np.diag_indices(parameter_count)] = 2 * quadratic

    cross_index = 1 + 2 * parameter_count
    for first in range(parameter_count):
        for second in range(first + 1, parameter_count):
            value = coefficients[cross_index]
            hessian[first, second] = value
            hessian[second, first] = value
            cross_index += 1

    result = {
        "status": "fitted",
        "sample_count": int(scores.size),
        "feature_count": int(design.shape[1]),
        "parameter_names": varying_names,
        "r_squared": r_squared(scores, prediction),
        "fixed_parameters": fixed,
        "standardized_coefficients": {
            name: float(value) for name, value in zip(feature_names, coefficients)
        },
    }

    eigenvalues = np.linalg.eigvalsh(hessian)
    tolerance = max(float(np.max(np.abs(eigenvalues))) * 1e-8, 1e-12)
    if np.any(np.abs(eigenvalues) <= tolerance):
        result["stationary_point"] = {"type": "no_unique_stationary_point"}
        return result

    stationary_standardized = np.linalg.solve(-hessian, linear)
    stationary_parameters = means + scales * stationary_standardized
    if np.all(eigenvalues > tolerance):
        stationary_type = "minimum"
    elif np.all(eigenvalues < -tolerance):
        stationary_type = "maximum"
    else:
        stationary_type = "saddle"

    minima = parameters[:, varying].min(axis=0)
    maxima = parameters[:, varying].max(axis=0)
    result["stationary_point"] = {
        "type": stationary_type,
        "parameters": {
            name: float(value) for name, value in zip(varying_names, stationary_parameters)
        },
        "within_scanned_ranges": bool(np.all(
            (stationary_parameters >= minima) & (stationary_parameters <= maxima)
        )),
        "predicted_score": float(
            coefficients[0]
            + linear @ stationary_standardized
            + 0.5 * stationary_standardized @ hessian @ stationary_standardized
        ),
    }
    return result


def analyze(summary_path, output_dir):
    with summary_path.open(encoding="utf-8-sig", newline="") as summary_file:
        rows = [
            row for row in csv.DictReader(summary_file)
            if row.get("status") == "completed"
        ]

    analysis = {}
    correlation_rows = []
    for score_name in SCORE_NAMES:
        usable = [row for row in rows if finite_float(row.get(score_name)) is not None]
        if not usable:
            analysis[score_name] = {"status": "no_valid_scores"}
            continue

        parameters = np.array([
            [float(row[name]) for name in PARAMETER_NAMES] for row in usable
        ])
        scores = np.array([float(row[score_name]) for row in usable])
        best = max(usable, key=lambda row: float(row[score_name]))
        worst = min(usable, key=lambda row: float(row[score_name]))
        correlations = {}

        for index, parameter_name in enumerate(PARAMETER_NAMES):
            values = parameters[:, index]
            if np.std(values) == 0 or np.std(scores) == 0:
                correlation = None
            else:
                correlation = finite_or_none(np.corrcoef(values, scores)[0, 1])
            correlations[parameter_name] = correlation
            correlation_rows.append({
                "score": score_name,
                "parameter": parameter_name,
                "pearson_correlation": correlation,
            })

        valid_correlations = {
            name: value for name, value in correlations.items() if value is not None
        }
        most_correlated = None
        if valid_correlations:
            most_correlated = max(valid_correlations, key=lambda name: abs(valid_correlations[name]))

        analysis[score_name] = {
            "status": "analyzed",
            "sample_count": len(usable),
            "best_observed": {
                "dataset_dir": best["dataset_dir"], "value": float(best[score_name])
            },
            "worst_observed": {
                "dataset_dir": worst["dataset_dir"], "value": float(worst[score_name])
            },
            "pearson_correlations": correlations,
            "most_correlated_parameter": most_correlated,
            "linear_regression": fit_linear(parameters, scores, PARAMETER_NAMES),
            "quadratic_regression": fit_quadratic(parameters, scores, PARAMETER_NAMES),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    analysis_path = output_dir / "score_parameter_analysis.json"
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    correlation_path = output_dir / "score_parameter_correlations.csv"
    with correlation_path.open("w", encoding="utf-8-sig", newline="") as correlation_file:
        writer = csv.DictWriter(
            correlation_file,
            fieldnames=("score", "parameter", "pearson_correlation"),
        )
        writer.writeheader()
        writer.writerows(correlation_rows)

    for score_name, result in analysis.items():
        print(f"\n{score_name}: {result['status']}")
        if result["status"] != "analyzed":
            continue
        print(f"样本数：{result['sample_count']}")
        print(f"最相关参数：{result['most_correlated_parameter']}")
        print(f"实测最高：{result['best_observed']}")
        quadratic = result["quadratic_regression"]
        if quadratic and quadratic["status"] == "fitted":
            print(f"二次拟合 R²：{quadratic['r_squared']}")
            print(f"二次拟合驻点：{quadratic['stationary_point']}")

    print(f"\n关系分析：{analysis_path}")
    print(f"相关系数表：{correlation_path}")


def run():
    args = parse_args()
    summary_path = Path(args.summary).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir else summary_path.parent
    )
    analyze(summary_path, output_dir)


if __name__ == "__main__":
    run()
