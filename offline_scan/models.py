"""Grouped, held-out response models for offline experimental scans.

The sampling unit is an experimental dataset row, not an individual atom.  These
models describe associations in the scanned region and do not identify causes.
No network access, data upload, or automatic package installation is performed.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


class MeanRegressor:
    """Training-mean reference with the same predict interface as fitted models."""

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_, dtype=float)


class BoundedRegressor:
    """Apply the same physical score bounds during validation and deployment."""

    def __init__(self, estimator, bounds):
        self.estimator = estimator
        self.bounds = list(bounds)

    def fit(self, X, y):
        self.estimator.fit(X, y)
        return self

    def predict(self, X):
        values = np.asarray(self.estimator.predict(X), dtype=float)
        lower, upper = self.bounds
        if lower is not None:
            values = np.maximum(values, lower)
        if upper is not None:
            values = np.minimum(values, upper)
        return values


def _finite(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if np.isfinite(number) else None


def _setting_group(row, parameter_names):
    # Recompute from actual coordinates: an incorrectly assigned setting_id must
    # not put exact repetitions on opposite sides of a fallback CV split.
    coordinates = [float(row[name]) for name in parameter_names]
    coordinates = [0.0 if v == 0 else v for v in coordinates]
    payload = json.dumps(coordinates, separators=(",", ":"))
    return "setting:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def choose_groups(rows, parameter_names, min_groups):
    """Prefer complete batch metadata; otherwise keep exact settings together.

    Complete metadata describing only one batch does not permit a claim of
    cross-batch validation.  Fallback validation is explicitly labeled as a
    within-scan, unseen-setting estimate.
    """
    batch = [str(row.get("batch_id") or "").strip() for row in rows]
    warnings = []
    complete = bool(batch) and all(batch)
    # When multiple complete batches exist, do not silently replace a failed
    # minimum-batch requirement with easier within-scan validation.
    if complete and len(set(batch)) >= 2:
        return np.asarray(["batch:" + v for v in batch]), "batch", warnings
    if any(batch):
        reason = "incomplete batch metadata" if not complete else "too few independent batches"
        warnings.append(
            reason + "; grouped validation uses exact settings and does not establish cross-batch stability."
        )
    else:
        warnings.append(
            "No batch metadata: exact settings stay in one fold, but nearby settings may share drift; "
            "reported validation does not establish cross-batch stability."
        )
    groups = np.asarray([_setting_group(row, parameter_names) for row in rows])
    return groups, "setting", warnings


def make_group_folds(groups, fold_count, seed):
    """Deterministic, size-balanced folds without splitting a group."""
    groups = np.asarray(groups)
    counts = Counter(groups.tolist())
    keys = sorted(counts)
    number = min(int(fold_count), len(keys))
    if number < 2:
        return []
    rng = np.random.default_rng(seed)
    keys = [keys[i] for i in rng.permutation(len(keys))]
    keys.sort(key=lambda key: -counts[key])
    assignments = [[] for _ in range(number)]
    sizes = np.zeros(number, dtype=int)
    for key in keys:
        index = int(np.argmin(sizes))
        assignments[index].append(key)
        sizes[index] += counts[key]
    all_indices = np.arange(groups.size)
    return [
        (all_indices[~np.isin(groups, keys)], all_indices[np.isin(groups, keys)])
        for keys in assignments
    ]


def _ridge(alpha, bounds):
    # Every scaler is fit inside its own training fold.  Input units remain
    # unchanged at the public model.predict interface.
    estimator = Pipeline([
        ("scale", StandardScaler()),
        ("quadratic", PolynomialFeatures(degree=2, include_bias=False)),
        ("ridge", Ridge(alpha=float(alpha))),
    ])
    return BoundedRegressor(estimator, bounds)


def _forest(config, bounds, seed):
    settings = config["forest"]
    estimator = RandomForestRegressor(
        n_estimators=int(settings["n_estimators"]),
        min_samples_leaf=int(settings["min_samples_leaf"]),
        max_features=settings["max_features"],
        n_jobs=int(settings.get("n_jobs", 1)),
        random_state=int(seed),
    )
    return BoundedRegressor(estimator, bounds)


def _tune_ridge(X, y, groups, config, bounds, seed):
    alphas = np.asarray(config["ridge_alphas"], dtype=float)
    folds = make_group_folds(groups, config["validation"]["folds"], seed)
    if not folds:
        # A declared, reproducible fallback.  Outer test outcomes never choose
        # a hyperparameter when an inner split is impossible.
        return float(alphas[len(alphas) // 2]), "configured_middle_no_inner_groups"
    losses = np.zeros(len(alphas), dtype=float)
    total = 0
    for train, test in folds:
        for index, alpha in enumerate(alphas):
            model = _ridge(alpha, bounds).fit(X[train], y[train])
            losses[index] += float(np.sum((model.predict(X[test]) - y[test])**2))
        total += test.size
    return float(alphas[int(np.argmin(losses / total))]), "grouped_inner_cv"


def _metrics(y, prediction, baseline):
    mse = float(np.mean((prediction - y)**2))
    variance = float(np.mean((y - np.mean(y))**2))
    baseline_mse = float(np.mean((baseline - y)**2))
    return {
        "mse": mse,
        "mae": float(np.mean(np.abs(prediction - y))),
        "r_squared": float(1 - mse / variance) if variance > 0 else None,
        "baseline_skill": float(1 - mse / baseline_mse) if baseline_mse > 0 else None,
    }


def analyze_models(rows, config):
    """Fit and validate all requested targets, retaining private model objects.

    Public return keys are JSON serializable.  ``_fits`` contains importable
    fitted Python objects for the diagnostics/report code and optional local
    persistence.  Predictions always accept original parameter units.
    """
    output = {"validation": [], "predictions": [], "importance": [],
              "warnings": [], "_fits": {}}
    names = [item["name"] for item in config["parameters"]]
    seed = int(config["seed"])
    minimum = config["validation"]
    repeats = int(config["importance_repeats"])
    output["warnings"].extend([
        "Models use equal weight per experimental dataset row. Atom counts are not treated as independent regression samples.",
        "The final model is selected using outer-CV results. Individual candidate predictions are held out, "
        "but the selected winner's reported performance is exploratory and requires a new batch for confirmation.",
        "Permutation importance is an out-of-sample association measure, not a causal effect; "
        "correlated controls can share or distort importance. Permutation variability is not a calibrated confidence interval.",
    ])
    for target_spec in config["targets"]:
        target = target_spec["name"]
        bounds = target_spec["range"]
        valid_rows = []
        for row in rows:
            values = [_finite(row.get(name)) for name in names]
            value = _finite(row.get(target))
            if value is None or any(v is None for v in values):
                continue
            if bounds[0] is not None and value < bounds[0]:
                continue
            if bounds[1] is not None and value > bounds[1]:
                continue
            valid_rows.append(row)
        if len(valid_rows) != len(rows):
            output["warnings"].append(
                f"{target}: {len(rows)-len(valid_rows)} rows lack finite valid target/parameter values; excluded only for this target."
            )
        groups, grouping, warnings = choose_groups(valid_rows, names, int(minimum["min_groups"]))
        output["warnings"].extend(f"{target}: {message}" for message in warnings)
        group_count = len(set(groups.tolist()))
        common = {"target": target, "n_samples": len(valid_rows),
                  "n_groups": group_count, "grouping": grouping}
        if len(valid_rows) < int(minimum["min_samples"]) or group_count < int(minimum["min_groups"]):
            output["validation"].append({**common, "model": "none",
                "status": "insufficient_independent_data", "outer_folds": 0,
                "mse": None, "mae": None, "r_squared": None, "baseline_skill": None,
                "fold_mse_sd": None, "selected_exploratory": False})
            continue
        X = np.asarray([[float(row[name]) for name in names] for row in valid_rows])
        y = np.asarray([float(row[target]) for row in valid_rows])
        folds = make_group_folds(groups, minimum["folds"], seed)
        if not folds:
            continue  # guarded above; retained for invalid caller-supplied fold settings
        degenerate = bool(np.all(np.ptp(X, axis=0) == 0) or np.ptp(y) == 0)
        model_names = ["mean_baseline"] if degenerate else ["mean_baseline", "quadratic_ridge", "random_forest"]
        if degenerate:
            output["warnings"].append(f"{target}: constant inputs or target; only the mean baseline is meaningful.")
        predictions = {name: np.full(len(y), np.nan) for name in model_names}
        fold_losses = {name: [] for name in model_names}
        permutation = {name: np.zeros((len(names), repeats)) for name in model_names if name != "mean_baseline"}
        fold_alphas = []
        for fold_index, (train, test) in enumerate(folds):
            baseline = BoundedRegressor(MeanRegressor(), bounds).fit(X[train], y[train])
            fitted = {"mean_baseline": baseline}
            if not degenerate:
                alpha, alpha_status = _tune_ridge(X[train], y[train], groups[train], config, bounds, seed + fold_index)
                fold_alphas.append({"fold": fold_index, "alpha": alpha, "selection": alpha_status})
                fitted["quadratic_ridge"] = _ridge(alpha, bounds).fit(X[train], y[train])
                fitted["random_forest"] = _forest(config, bounds, seed + fold_index).fit(X[train], y[train])
            for model_name, model in fitted.items():
                predicted = model.predict(X[test])
                predictions[model_name][test] = predicted
                base_loss = float(np.mean((predicted - y[test])**2))
                fold_losses[model_name].append(base_loss)
                for index, estimate in zip(test, predicted):
                    row = valid_rows[int(index)]
                    output["predictions"].append({
                        "row_id": str(row.get("row_id", index)),
                        "setting_id": str(row.get("setting_id", _setting_group(row, names))),
                        "batch_id": str(row.get("batch_id") or ""),
                        "target": target, "model": model_name, "fold": fold_index,
                        "group_id": str(groups[index]), "grouping": grouping,
                        "observed": float(y[index]), "predicted": float(estimate),
                        "residual": float(y[index] - estimate),
                        "train_mean": float(np.mean(y[train])),
                    })
                if model_name in permutation and repeats:
                    # Reuse identical permutations for all model candidates.
                    rng = np.random.default_rng(seed + fold_index)
                    for parameter_index in range(len(names)):
                        for repeat in range(repeats):
                            changed = X[test].copy()
                            changed[:, parameter_index] = changed[rng.permutation(test.size), parameter_index]
                            loss = float(np.mean((model.predict(changed) - y[test])**2))
                            permutation[model_name][parameter_index, repeat] += (loss-base_loss) * test.size / len(y)
        scores = {name: _metrics(y, prediction, predictions["mean_baseline"])
                  for name, prediction in predictions.items()}
        # Baseline first in ties: no false learned signal from a constant target.
        winner = min(model_names, key=lambda name: scores[name]["mse"])
        for name in model_names:
            output["validation"].append({**common, "model": name,
                "status": "constant_inputs_or_target" if degenerate else "validated_candidate",
                "outer_folds": len(folds), **scores[name],
                "fold_mse_sd": float(np.std(fold_losses[name])),
                "selected_exploratory": name == winner,
                "outer_ridge_alphas": fold_alphas if name == "quadratic_ridge" else [],
                "weighting": "equal_experimental_rows"})
        for name, values in permutation.items():
            for index, parameter in enumerate(names):
                output["importance"].append({"target": target, "model": name,
                    "parameter": parameter,
                    "delta_mse": float(np.mean(values[index])) if repeats else None,
                    "permutation_sd": float(np.std(values[index])) if repeats else None,
                    "repeats": repeats, "interpretation": "heldout_permutation_not_causal"})
        all_models = {"mean_baseline": BoundedRegressor(MeanRegressor(), bounds).fit(X, y)}
        final_alpha = None
        if not degenerate:
            final_alpha, _ = _tune_ridge(X, y, groups, config, bounds, seed)
            all_models["quadratic_ridge"] = _ridge(final_alpha, bounds).fit(X, y)
            all_models["random_forest"] = _forest(config, bounds, seed).fit(X, y)
        scales = np.std(X, axis=0)
        scales[scales == 0] = 1
        output["_fits"][target] = {
            "model": all_models[winner], "rows": valid_rows, "X": X, "y": y,
            "scales": scales, "parameter_names": names,
            "cv_skill": scores[winner]["baseline_skill"], "model_name": winner,
            "target_range": bounds, "all_models": all_models,
            "group_ids": groups, "ridge_alpha": final_alpha,
            "selection_note": "Exploratory winner; independent new-batch validation required.",
        }
    output["warnings"] = list(dict.fromkeys(output["warnings"]))
    return output
