#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scan_state_resolved import PARAMETER_NAMES


SCORE_NAMES = ("S_good", "S_purity", "S_fisher")
RIDGE_ALPHAS = np.logspace(-6, 3, 16)


def parse_args():
    parser = argparse.ArgumentParser(
        description="分析八个扫描参数与三个评分的非线性关系、二次 Ridge 回归和有约束极值。"
    )
    parser.add_argument("--summary", required=True, help="scan_summary.csv 路径")
    parser.add_argument("--output-dir", help="默认写入 summary 所在目录")
    parser.add_argument("--bins", type=int, default=10, help="单参数趋势图的分箱数量")
    parser.add_argument("--folds", type=int, default=5, help="Ridge 交叉验证折数")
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


def solve_ridge(design, scores, alpha):
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0
    return np.linalg.solve(
        design.T @ design + alpha * penalty + 1e-12 * np.eye(design.shape[1]),
        design.T @ scores,
    )


def make_folds(sample_count, fold_count, seed=2709):
    fold_count = min(sample_count, fold_count)
    indices = np.random.default_rng(seed).permutation(sample_count)
    return np.array_split(indices, fold_count)


def quadratic_diagnostics(coefficients, parameter_count):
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
    return linear, hessian


def model_value(coefficients, linear, hessian, standardized):
    return float(
        coefficients[0]
        + linear @ standardized
        + 0.5 * standardized @ hessian @ standardized
    )


def stationary_point(coefficients, linear, hessian, means, scales, parameters, names):
    eigenvalues = np.linalg.eigvalsh(hessian)
    tolerance = max(float(np.max(np.abs(eigenvalues))) * 1e-8, 1e-12)
    if np.any(np.abs(eigenvalues) <= tolerance):
        return {"type": "no_unique_stationary_point"}

    stationary_standardized = np.linalg.solve(-hessian, linear)
    stationary_parameters = means + scales * stationary_standardized
    if np.all(eigenvalues > tolerance):
        stationary_type = "minimum"
    elif np.all(eigenvalues < -tolerance):
        stationary_type = "maximum"
    else:
        stationary_type = "saddle"
    minima = parameters.min(axis=0)
    maxima = parameters.max(axis=0)
    return {
        "type": stationary_type,
        "parameters": {
            name: float(value) for name, value in zip(names, stationary_parameters)
        },
        "within_scanned_ranges": bool(np.all(
            (stationary_parameters >= minima) & (stationary_parameters <= maxima)
        )),
        "predicted_score": model_value(
            coefficients, linear, hessian, stationary_standardized
        ),
    }


def bounded_extrema(coefficients, linear, hessian, means, scales, parameters, names):
    try:
        from scipy.optimize import minimize
    except ImportError:
        return {"status": "scipy_required"}

    lower = (parameters.min(axis=0) - means) / scales
    upper = (parameters.max(axis=0) - means) / scales
    bounds = list(zip(lower, upper))
    rng = np.random.default_rng(2709)
    starts = [np.clip(np.zeros_like(lower), lower, upper)]
    starts.extend(rng.uniform(lower, upper, size=(7, lower.size)))

    def optimize(maximize):
        best_result = None
        best_value = np.inf
        for start in starts:
            objective = lambda z: -model_value(coefficients, linear, hessian, z) if maximize else model_value(coefficients, linear, hessian, z)
            result = minimize(
                objective, start, method="L-BFGS-B", bounds=bounds,
                options={"maxiter": 1000, "ftol": 1e-15, "gtol": 1e-10},
            )
            if result.fun < best_value:
                best_result = result
                best_value = result.fun
        actual = means + scales * best_result.x
        return {
            "parameters": {name: float(value) for name, value in zip(names, actual)},
            "predicted_score": model_value(coefficients, linear, hessian, best_result.x),
            "optimizer_success": bool(best_result.success),
        }

    return {
        "maximum": optimize(maximize=True),
        "minimum": optimize(maximize=False),
    }


def fit_quadratic(parameters, scores, names, fold_count):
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

    folds = make_folds(scores.size, fold_count)
    cv_predictions = np.full((RIDGE_ALPHAS.size, scores.size), np.nan)
    for fold in folds:
        train = np.setdiff1d(np.arange(scores.size), fold)
        train_means = parameters[train][:, varying].mean(axis=0)
        train_scales = parameters[train][:, varying].std(axis=0)
        train_scales[train_scales == 0] = 1
        train_standardized = (parameters[train][:, varying] - train_means) / train_scales
        test_standardized = (parameters[fold][:, varying] - train_means) / train_scales
        train_design, _ = quadratic_features(train_standardized)
        test_design, _ = quadratic_features(test_standardized)
        for alpha_index, alpha in enumerate(RIDGE_ALPHAS):
            coefficients = solve_ridge(train_design, scores[train], alpha)
            cv_predictions[alpha_index, fold] = test_design @ coefficients

    mse = np.mean((cv_predictions - scores) ** 2, axis=1)
    best_alpha_index = int(np.argmin(mse))
    best_alpha = float(RIDGE_ALPHAS[best_alpha_index])
    coefficients = solve_ridge(design, scores, best_alpha)
    prediction = design @ coefficients
    linear, hessian = quadratic_diagnostics(coefficients, parameter_count)
    variable_parameters = parameters[:, varying]

    return {
        "status": "fitted",
        "model": "quadratic_ridge",
        "sample_count": int(scores.size),
        "feature_count": int(design.shape[1]),
        "parameter_names": varying_names,
        "ridge_alpha": best_alpha,
        "cv_r_squared": r_squared(scores, cv_predictions[best_alpha_index]),
        "cv_mse": float(mse[best_alpha_index]),
        "training_r_squared": r_squared(scores, prediction),
        "fixed_parameters": fixed,
        "standardized_coefficients": {
            name: float(value) for name, value in zip(feature_names, coefficients)
        },
        "stationary_point": stationary_point(
            coefficients, linear, hessian, means, scales,
            variable_parameters, varying_names,
        ),
        "bounded_extrema": bounded_extrema(
            coefficients, linear, hessian, means, scales,
            variable_parameters, varying_names,
        ),
    }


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
            name: float(value) for name, value in zip(varying_names, coefficients[1:])
        },
        "r_squared": r_squared(scores, prediction),
        "fixed_parameters": fixed,
    }


def save_trend_figures(parameters, scores, score_name, output_dir, bins):
    score_directory = output_dir / "score_parameter_trends" / score_name
    score_directory.mkdir(parents=True, exist_ok=True)
    for index, parameter_name in enumerate(PARAMETER_NAMES):
        values = parameters[:, index]
        if np.ptp(values) == 0:
            continue
        edges = np.linspace(values.min(), values.max(), bins + 1)
        assignments = np.clip(np.digitize(values, edges[1:-1]), 0, bins - 1)
        centers = []
        means = []
        errors = []
        for bin_index in range(bins):
            selected = scores[assignments == bin_index]
            if selected.size == 0:
                continue
            centers.append(float(np.mean(values[assignments == bin_index])))
            means.append(float(np.mean(selected)))
            errors.append(float(np.std(selected) / np.sqrt(selected.size)))

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(values, scores, s=14, alpha=0.3)
        ax.errorbar(centers, means, yerr=errors, color="tab:red", marker="o", capsize=3)
        ax.set_xlabel(parameter_name)
        ax.set_ylabel(score_name)
        ax.set_title(f"{score_name} vs {parameter_name}")
        fig.savefig(score_directory / f"{parameter_name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def analyze(summary_path, output_dir, bins, fold_count):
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

        save_trend_figures(parameters, scores, score_name, output_dir, bins)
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
            "quadratic_regression": fit_quadratic(parameters, scores, PARAMETER_NAMES, fold_count),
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
        print(f"最相关参数（仅 Pearson 基线）：{result['most_correlated_parameter']}")
        print(f"实测最高：{result['best_observed']}")
        quadratic = result["quadratic_regression"]
        if quadratic and quadratic["status"] == "fitted":
            print(f"二次 Ridge alpha：{quadratic['ridge_alpha']}")
            print(f"交叉验证 R²：{quadratic['cv_r_squared']}")
            print(f"训练集 R²：{quadratic['training_r_squared']}")
            print(f"范围内模型极值：{quadratic['bounded_extrema']}")

    print(f"\n关系分析：{analysis_path}")
    print(f"相关系数表：{correlation_path}")
    print(f"分箱趋势图目录：{output_dir / 'score_parameter_trends'}")


def run():
    args = parse_args()
    if args.bins <= 0 or args.folds < 2:
        raise SystemExit("bins 必须为正整数，folds 至少为 2。")
    summary_path = Path(args.summary).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir else summary_path.parent
    )
    analyze(summary_path, output_dir, args.bins, args.folds)


if __name__ == "__main__":
    run()
