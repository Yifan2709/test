"""Support-aware, descriptive diagnostics for irregular offline scans.

No function in this module reads remote resources or executes experiments.
Matched differences are observational associations; model slices are not causal
effects. Unsupported coordinates remain explicit in the returned records.
"""
from collections import defaultdict
from itertools import combinations

import numpy as np


def _finite(value):
    try:
        return np.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _identity(row, names):
    return str(row.get("setting_id") or tuple(float(row[n]) for n in names))


def _row_id(row, index):
    return str(row.get("row_id", index))


def _scales(X):
    scales = np.std(X, axis=0)
    return np.where(scales > 0, scales, 1.0)


def _max_distances(A, B, scales):
    if A.shape[1] == 0:
        return np.zeros((len(A), len(B)))
    return np.max(np.abs((A[:, None, :] - B[None, :, :]) / scales), axis=2)


def _support_radius(X, scales, quantile, neighbors=1):
    X = np.unique(X, axis=0)
    if len(X) <= neighbors:
        return None
    distances = _max_distances(X, X, scales)
    np.fill_diagonal(distances, np.inf)
    kth = np.partition(distances, neighbors - 1, axis=1)[:, neighbors - 1]
    return float(np.quantile(kth, quantile))


def _predict(fit, X, target_config):
    values = np.asarray(fit["model"].predict(X), dtype=float)
    lower, upper = target_config["range"]
    if lower is not None:
        values = np.maximum(values, lower)
    if upper is not None:
        values = np.minimum(values, upper)
    return values


def _correlation(X):
    matrix = np.zeros((X.shape[1], X.shape[1]))
    varying = np.std(X, axis=0) > 0
    indexes = np.flatnonzero(varying)
    if len(indexes) > 1:
        matrix[np.ix_(indexes, indexes)] = np.corrcoef(X[:, indexes], rowvar=False)
    for index in indexes:
        matrix[index, index] = 1.0
    return matrix


def _coverage(rows, config):
    names = [p["name"] for p in config["parameters"]]
    coverage = []
    for name in names:
        values = [float(r[name]) for r in rows if _finite(r.get(name))]
        coverage.append({"parameter": name, "min": min(values) if values else None,
                         "max": max(values) if values else None,
                         "unique_count": len(set(values)),
                         "fixed": len(set(values)) <= 1,
                         "missing_count": len(rows) - len(values)})
    complete = [r for r in rows if all(_finite(r.get(n)) for n in names)]
    correlations = []
    if complete:
        X = np.asarray([[float(r[n]) for n in names] for r in complete])
        corr = _correlation(X)
        for first, second in combinations(range(len(names)), 2):
            fixed = np.ptp(X[:, first]) == 0 or np.ptp(X[:, second]) == 0
            value = None if fixed else float(corr[first, second])
            correlations.append({"parameter_a": names[first], "parameter_b": names[second],
                                 "correlation": value,
                                 "confounded": value is not None and abs(value) >= config["effects"]["max_correlated"]})
    return coverage, correlations, complete


def _replicates(rows, config):
    names = [p["name"] for p in config["parameters"]]
    groups, batches = defaultdict(list), defaultdict(list)
    for row in rows:
        groups[_identity(row, names)].append(row)
        batches[str(row.get("batch_id") or "unknown")].append(row)
    repeats, batch_records = [], []
    for identity, records in groups.items():
        if len(records) < 2:
            continue
        for target in config["targets"]:
            values = [float(r[target["name"]]) for r in records if _finite(r.get(target["name"]))]
            if not values:
                continue
            repeats.append({"setting_id": identity, "target": target["name"], "n": len(values),
                            "batch_count": len(set(str(r.get("batch_id") or "unknown") for r in records)),
                            "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                            "min": min(values), "max": max(values),
                            "note": "Run-to-run spread; not an atom-count standard error."})
    for batch, records in batches.items():
        for target in config["targets"]:
            values = [float(r[target["name"]]) for r in records if _finite(r.get(target["name"]))]
            if values:
                batch_records.append({"batch_id": batch, "target": target["name"], "n": len(values),
                                      "mean": float(np.mean(values)),
                                      "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                                      "note": "Different batch parameter mixtures can explain mean differences; not a drift estimate."})
    return repeats, batch_records


def _matched_pairs(rows, config):
    names = [p["name"] for p in config["parameters"]]
    settings = config["effects"]
    X = np.asarray([[float(r[n]) for n in names] for r in rows])
    scales = _scales(X)
    corr = _correlation(X)
    pairs, summaries = [], []
    rng = np.random.default_rng(config["seed"])
    for column, name in enumerate(names):
        others = [i for i in range(len(names)) if i != column]
        confounded = any(abs(corr[column, i]) >= settings["max_correlated"] for i in others)
        fixed = np.ptp(X[:, column]) == 0
        candidates = []
        if not fixed and not confounded:
            for first, second in combinations(range(len(rows)), 2):
                batch_a = str(rows[first].get("batch_id") or "")
                batch_b = str(rows[second].get("batch_id") or "")
                if batch_a != batch_b:
                    continue
                delta = (X[second, column] - X[first, column]) / scales[column]
                if abs(delta) < settings["min_target_difference"]:
                    continue
                distance = float(np.max(np.abs((X[first, others] - X[second, others]) / scales[others]))) if others else 0.0
                if distance > settings["match_tolerance"]:
                    continue
                lo, hi = (first, second) if delta > 0 else (second, first)
                candidates.append((distance, lo, hi))
        candidates.sort(key=lambda c: (c[0], c[1], c[2]))
        for target in config["targets"]:
            target_name = target["name"]
            selected, used_settings = [], set()
            for distance, lo, hi in candidates:
                if not _finite(rows[lo].get(target_name)) or not _finite(rows[hi].get(target_name)):
                    continue
                low_setting, high_setting = _identity(rows[lo], names), _identity(rows[hi], names)
                if low_setting in used_settings or high_setting in used_settings:
                    continue
                used_settings.update([low_setting, high_setting])
                record = {"parameter": name, "target": target_name,
                          "row_low": _row_id(rows[lo], lo), "row_high": _row_id(rows[hi], hi),
                          "batch_id": str(rows[lo].get("batch_id") or ""),
                          "x_low": float(X[lo, column]), "x_high": float(X[hi, column]),
                          "delta_x": float(X[hi, column] - X[lo, column]),
                          "delta_y": float(rows[hi][target_name]) - float(rows[lo][target_name]),
                          "other_max_distance": distance}
                selected.append(record)
            pairs.extend(selected)
            status = ("fixed" if fixed else "confounded" if confounded else
                      "supported_association" if len(selected) >= settings["min_pairs"] else "insufficient_matches")
            summary = {"parameter": name, "target": target_name, "status": status,
                       "pair_count": len(selected), "disjoint_pair_count": len(selected),
                       "mean_change": None, "median_slope": None,
                       "bootstrap_low": None, "bootstrap_high": None,
                       "note": "Disjoint setting pairs; observational association, not causal. Bootstrap range is resampling sensitivity, not a calibrated confidence interval."}
            if selected:
                changes = np.array([r["delta_y"] for r in selected])
                summary["mean_change"] = float(changes.mean())
                summary["median_slope"] = float(np.median([r["delta_y"] / r["delta_x"] for r in selected]))
                if status == "supported_association" and settings["bootstrap_repeats"] > 0:
                    groups = defaultdict(list)
                    for pair_index, record in enumerate(selected):
                        groups[record["batch_id"] or "unknown"].append(pair_index)
                    block_values = list(groups.values())
                    samples = []
                    for _ in range(settings["bootstrap_repeats"]):
                        if len(block_values) > 1:
                            pick = rng.integers(0, len(block_values), size=len(block_values))
                            indexes = np.concatenate([block_values[i] for i in pick])
                        else:
                            indexes = rng.integers(0, len(changes), size=len(changes))
                        samples.append(float(changes[indexes].mean()))
                    quantiles = settings["bootstrap_quantiles"]
                    summary["bootstrap_low"], summary["bootstrap_high"] = [float(v) for v in np.quantile(samples, quantiles)]
            summaries.append(summary)
    return pairs, summaries


def _effects(config, model_results):
    effects, statuses = [], []
    cfg = config["effects"]
    for target in config["targets"]:
        name = target["name"]
        fit = model_results.get("_fits", {}).get(name)
        if fit is None or fit.get("cv_skill") is None or fit["cv_skill"] <= config["suggestions"]["min_prediction_skill"]:
            statuses.extend({"parameter": p["name"], "target": name, "status": "insufficient_predictive_skill",
                             "note": "No model effect claim: grouped held-out skill is absent or insufficient."} for p in config["parameters"])
            continue
        X = np.asarray(fit["X"], dtype=float)
        support_X = np.unique(X, axis=0)
        scales = _scales(X)
        corr = _correlation(X)
        radius = _support_radius(X, scales, cfg["support_quantile"])
        for column, parameter in enumerate(fit["parameter_names"]):
            if np.ptp(X[:, column]) == 0:
                statuses.append({"parameter": parameter, "target": name, "status": "fixed", "note": "Parameter did not vary."})
                continue
            if any(abs(corr[column, other]) >= cfg["max_correlated"] for other in range(X.shape[1]) if other != column):
                statuses.append({"parameter": parameter, "target": name, "status": "confounded",
                                 "note": "Strong parameter correlation prevents a separate-effect interpretation."})
                continue
            edges = np.unique(np.quantile(X[:, column], np.linspace(0, 1, cfg["bins"] + 1)))
            records = []
            for index in range(len(edges) - 1):
                lo, hi = edges[index:index + 2]
                mask = (X[:, column] >= lo) & (X[:, column] <= hi if index == len(edges) - 2 else X[:, column] < hi)
                observed = np.unique(X[mask], axis=0)
                supported = len(observed) >= cfg["min_bin_count"] and radius is not None
                local_change = None
                count = 0
                if supported:
                    lower, upper = observed.copy(), observed.copy()
                    lower[:, column], upper[:, column] = lo, hi
                    lower_distance = _max_distances(lower, support_X, scales).min(axis=1)
                    upper_distance = _max_distances(upper, support_X, scales).min(axis=1)
                    valid = (lower_distance <= radius) & (upper_distance <= radius)
                    count = int(valid.sum())
                    supported = count >= cfg["min_bin_count"]
                    if supported:
                        local_change = float(np.mean(_predict(fit, upper[valid], target) - _predict(fit, lower[valid], target)))
                records.append({"parameter": parameter, "target": name, "bin_low": float(lo), "bin_high": float(hi),
                                "x": float((lo + hi) / 2), "value": None, "local_change": local_change,
                                "sample_count": count, "observed_count": int(mask.sum()), "supported": bool(supported),
                                "segment": None, "support_radius": radius,
                                "note": "Model-dependent local accumulated effect over distinct settings; proximity is a support heuristic, not a causal guarantee. No uncertainty interval is claimed."})
            # Never integrate across a bin with inadequate support.
            segment, running, current = 0, 0.0, []
            def center_segment(items):
                if not items:
                    return
                center = np.average([r["value"] for r in items], weights=[r["sample_count"] for r in items])
                for item in items:
                    item["value"] = float(item["value"] - center)
            for record in records:
                if not record["supported"]:
                    center_segment(current)
                    current, running = [], 0.0
                    segment += 1
                    continue
                record["value"] = running + record["local_change"] / 2
                running += record["local_change"]
                record["segment"] = segment
                current.append(record)
            center_segment(current)
            effects.extend(records)
            statuses.append({"parameter": parameter, "target": name,
                             "status": "exploratory_model_effect" if any(r["supported"] for r in records) else "insufficient_support",
                             "note": "Effect segments are centered separately; compare neither across gaps nor as measured causal responses."})
    return effects, statuses


def _pair_slices(config, model_results):
    cells, summaries, observed_points = [], [], []
    cfg = config["interactions"]
    for target in config["targets"]:
        target_name = target["name"]
        fit = model_results.get("_fits", {}).get(target_name)
        if fit is None or fit.get("cv_skill") is None or fit["cv_skill"] <= config["suggestions"]["min_prediction_skill"]:
            continue
        X = np.asarray(fit["X"], dtype=float)
        support_X = np.unique(X, axis=0)
        names = list(fit["parameter_names"])
        scales = _scales(X)
        varying = [i for i in range(len(names)) if np.ptp(X[:, i]) > 0]
        if len(varying) < 2:
            continue
        weights = defaultdict(float)
        for record in model_results.get("importance", []):
            if record.get("target") == target_name and record.get("model") == fit.get("model_name"):
                # Permutation importance may be disabled, yielding null scores.
                # Missing/nonfinite values provide no ranking evidence.
                if _finite(record.get("delta_mse")):
                    weights[record["parameter"]] += max(0.0, float(record["delta_mse"]))
        candidate_pairs = list(combinations(varying, 2))
        candidate_pairs.sort(key=lambda pair: -(weights[names[pair[0]]] + weights[names[pair[1]]]))
        center = np.median(X, axis=0)
        anchor_index = int(np.argmin(np.max(np.abs((X - center) / scales), axis=1)))
        anchor = X[anchor_index]
        radius = _support_radius(X, scales, config["effects"]["support_quantile"], cfg["min_cell_count"])
        corr = _correlation(X)
        for first, second in candidate_pairs[:cfg["top_pairs"]]:
            first_name, second_name = names[first], names[second]
            if abs(corr[first, second]) >= config["effects"]["max_correlated"]:
                summaries.append({"target": target_name, "parameter_a": first_name, "parameter_b": second_name,
                                  "status": "confounded", "interaction_rms": None, "supported_cells": 0,
                                  "note": "Strongly linked parameters; independent two-axis variation is unsupported."})
                continue
            xs = np.unique(np.quantile(X[:, first], np.linspace(0, 1, cfg["bins"])))
            ys = np.unique(np.quantile(X[:, second], np.linspace(0, 1, cfg["bins"])))
            grid = np.tile(anchor, (len(xs) * len(ys), 1))
            grid[:, first] = np.repeat(xs, len(ys))
            grid[:, second] = np.tile(ys, len(xs))
            distances = _max_distances(grid, support_X, scales)
            neighbor_counts = (distances <= radius).sum(axis=1) if radius is not None else np.zeros(len(grid), dtype=int)
            supported = neighbor_counts >= cfg["min_cell_count"]
            predictions = _predict(fit, grid, target)
            other_columns = [k for k in range(len(names)) if k not in (first, second)]
            near_anchor = (np.max(np.abs((X[:, other_columns] - anchor[other_columns]) / scales[other_columns]), axis=1) <= radius
                           if radius is not None and other_columns else np.full(len(X), radius is not None))
            for index in np.flatnonzero(near_anchor):
                observed_points.append({"target": target_name, "parameter_a": first_name, "parameter_b": second_name,
                                        "row_id": _row_id(fit["rows"][index], index), "x": float(X[index, first]),
                                        "y": float(X[index, second]), "anchor_row_id": _row_id(fit["rows"][anchor_index], anchor_index)})
            for position, point in enumerate(grid):
                cells.append({"target": target_name, "parameter_a": first_name, "parameter_b": second_name,
                              "x": float(point[first]), "y": float(point[second]),
                              "prediction": float(predictions[position]) if supported[position] else None,
                              "supported": bool(supported[position]), "neighbor_count": int(neighbor_counts[position]),
                              "nearest_distance": float(distances[position].min()), "support_radius": radius,
                              "anchor_row_id": _row_id(fit["rows"][anchor_index], anchor_index),
                              "anchor_parameters": {n: float(v) for n, v in zip(names, anchor)},
                              "note": "Conditional model slice at one observed anchor; support counts distinct settings using full-dimensional proximity. Projected nearby points are not exact two-parameter controls."})
            matrix = predictions.reshape(len(xs), len(ys))
            support_matrix = supported.reshape(len(xs), len(ys))
            mixed = []
            for i in range(len(xs) - 1):
                for j in range(len(ys) - 1):
                    if np.all(support_matrix[i:i+2, j:j+2]):
                        mixed.append(matrix[i+1, j+1] - matrix[i+1, j] - matrix[i, j+1] + matrix[i, j])
            summaries.append({"target": target_name, "parameter_a": first_name, "parameter_b": second_name,
                              "status": "exploratory_model_interaction" if mixed else "insufficient_supported_rectangles",
                              "interaction_rms": float(np.sqrt(np.mean(np.square(mixed)))) if mixed else None,
                              "supported_cells": int(supported.sum()), "supported_rectangles": len(mixed),
                              "note": "RMS mixed model differences on this grid only; model/grid-dependent, no significance or causal claim."})
    return cells, summaries, observed_points


def _suggestions(rows, config, model_results):
    suggestions, seen = [], set()
    names = [p["name"] for p in config["parameters"]]
    for target in config["targets"]:
        target_name = target["name"]
        fit = model_results.get("_fits", {}).get(target_name)
        if fit is None or fit.get("cv_skill") is None or fit["cv_skill"] <= config["suggestions"]["min_prediction_skill"]:
            continue
        values = _predict(fit, np.asarray(fit["X"]), target)
        # Re-test observed settings; never invent a physically feasible point from marginal bounds.
        for index in np.argsort(-values):
            row = fit["rows"][index]
            setting = _identity(row, names)
            if setting in seen:
                continue
            seen.add(setting)
            suggestions.append({"rank": len(suggestions) + 1, "target": target_name,
                                "type": "repeat_observed_setting", "row_id": _row_id(row, index),
                                "setting_id": setting, "predicted_score": float(values[index]),
                                "observed_score": float(row[target_name]),
                                "reason": "Observed promising setting proposed for replication; final-fit ranking is exploratory, not a validated optimum. Review all score tradeoffs before use.",
                                "parameters": {n: float(row[n]) for n in names},
                                "observed_targets": {t["name"]: float(row[t["name"]]) if _finite(row.get(t["name"])) else None for t in config["targets"]}})
            break
        if len(suggestions) >= config["suggestions"]["count"]:
            return suggestions
    return suggestions


def analyze_diagnostics(rows, config, model_results=None):
    """Return JSON-safe diagnostics; inputs are never changed."""
    coverage, correlations, valid_rows = _coverage(rows, config)
    warnings = ["Observed associations are descriptive, not causal mechanism identification."]
    if model_results is not None:
        warnings.append("Model-selected final-fit effects are conditional on model choice; held-out performance is reported separately.")
    if not valid_rows:
        return {"coverage": coverage, "correlations": correlations, "repeats": [], "batches": [],
                "matched_pairs": [], "matched_summary": [], "effects": [], "effect_status": [],
                "pair_slices": [], "pair_observed": [], "interaction_summary": [], "suggestions": [],
                "warnings": warnings + ["No complete parameter rows available."]}
    if any(not row.get("batch_id") for row in valid_rows):
        warnings.append("Some batch identifiers are missing; within-unknown-batch matches cannot control experimental drift.")
    repeats, batches = _replicates(valid_rows, config)
    matched_pairs, matched_summary = _matched_pairs(valid_rows, config)
    if model_results is None:
        effects, effect_status = [], []
        pair_slices, interaction_summary, pair_observed = [], [], []
        suggestions = []
    else:
        effects, effect_status = _effects(config, model_results)
        pair_slices, interaction_summary, pair_observed = _pair_slices(config, model_results)
        suggestions = _suggestions(valid_rows, config, model_results)
    return {"coverage": coverage, "correlations": correlations, "repeats": repeats, "batches": batches,
            "matched_pairs": matched_pairs, "matched_summary": matched_summary,
            "effects": effects, "effect_status": effect_status, "pair_slices": pair_slices,
            "pair_observed": pair_observed, "interaction_summary": interaction_summary, "suggestions": suggestions, "warnings": warnings}
