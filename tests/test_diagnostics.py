"""Synthetic diagnostics tests; no experiment files or remote services."""
import copy
import json
from pathlib import Path
import unittest

import numpy as np

from offline_scan.diagnostics import analyze_diagnostics


ROOT = Path(__file__).resolve().parents[1]


class LinearModel:
    def predict(self, X):
        return 0.2 + 0.4 * np.asarray(X)[:, 0] + 0.1 * np.asarray(X)[:, 1]


class InteractionModel:
    def predict(self, X):
        X = np.asarray(X)
        return 0.5 + 0.1 * X[:, 0] * X[:, 1]


def configuration():
    config = json.loads((ROOT / "analysis_config.json").read_text())
    config["parameters"] = [{"name": "x", "label": "x", "unit": "synthetic"},
                            {"name": "z", "label": "z", "unit": "synthetic"}]
    config["targets"] = [{"name": "S_good", "label": "synthetic score", "range": [0, 1], "denominator": "initial_count"}]
    config["effects"].update(min_pairs=3, bins=4, min_bin_count=4, bootstrap_repeats=12,
                             match_tolerance=0.1, min_target_difference=0.3)
    config["interactions"].update(top_pairs=1, bins=5, min_cell_count=3)
    return config


def rows_for(X, model=None, batches=None):
    model = model or LinearModel()
    y = model.predict(np.asarray(X))
    return [{"row_id": f"row-{i}", "setting_id": f"setting-{x}-{z}",
             "batch_id": batches[i] if batches is not None else "batch-a",
             "x": float(x), "z": float(z), "S_good": float(value), "initial_count": 500}
            for i, ((x, z), value) in enumerate(zip(X, y))]


def fitted(rows, model=None, skill=0.8):
    X = np.asarray([[r["x"], r["z"]] for r in rows])
    return {"importance": [], "_fits": {"S_good": {"model": model or LinearModel(), "rows": rows,
            "X": X, "y": np.array([r["S_good"] for r in rows]), "scales": np.std(X, axis=0),
            "parameter_names": ["x", "z"], "cv_skill": skill, "model_name": "synthetic_oracle"}}}


class DiagnosticsTests(unittest.TestCase):
    def test_matched_pairs_disjoint_repeats_preserved(self):
        X = [(x, z) for z in [0, 1, 2, 3] for x in [0, 1]]
        rows = rows_for(X)
        duplicate = dict(rows[0], row_id="repeat-0")
        rows.append(duplicate)
        before = copy.deepcopy(rows)
        result = analyze_diagnostics(rows, configuration(), {})
        x_pairs = [p for p in result["matched_pairs"] if p["parameter"] == "x"]
        self.assertEqual(len(x_pairs), 4)
        ids = [p[k] for p in x_pairs for k in ["row_low", "row_high"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(abs(p["delta_y"] - 0.4) < 1e-12 for p in x_pairs))
        self.assertTrue(any(r["n"] == 2 for r in result["repeats"]))
        self.assertEqual(rows, before)
        json.dumps(result, allow_nan=False)

    def test_cross_batch_matching_is_forbidden(self):
        rows = rows_for([(0, 0), (1, 0), (0, 1), (1, 1)], batches=["a", "b", "a", "b"])
        result = analyze_diagnostics(rows, configuration(), {})
        self.assertEqual([p for p in result["matched_pairs"] if p["parameter"] == "x"], [])

    def test_confounded_parameters_not_independent_effects(self):
        rows = rows_for([(v, v) for v in np.linspace(0, 1, 30)])
        result = analyze_diagnostics(rows, configuration(), fitted(rows))
        self.assertTrue(all(s["status"] == "confounded" for s in result["matched_summary"]))
        self.assertTrue(all(s["status"] == "confounded" for s in result["effect_status"]))
        self.assertEqual(result["effects"], [])
        self.assertEqual(result["pair_slices"], [])

    def test_low_cv_skill_suppresses_model_claims(self):
        rows = rows_for([(x, z) for x in np.linspace(0, 1, 8) for z in np.linspace(0, 1, 8)])
        result = analyze_diagnostics(rows, configuration(), fitted(rows, skill=-0.2))
        self.assertEqual(result["effects"], [])
        self.assertEqual(result["pair_slices"], [])
        self.assertEqual(result["suggestions"], [])
        self.assertTrue(all(s["status"] == "insufficient_predictive_skill" for s in result["effect_status"]))

    def test_linear_effect_and_supported_slices(self):
        rows = rows_for([(x, z) for x in np.linspace(0, 1, 10) for z in np.linspace(0, 1, 10)])
        result = analyze_diagnostics(rows, configuration(), fitted(rows))
        effect = [e for e in result["effects"] if e["parameter"] == "x" and e["supported"]]
        self.assertGreaterEqual(len(effect), 2)
        self.assertGreater(effect[-1]["value"], effect[0]["value"])
        self.assertGreater(len(result["pair_observed"]), 0)
        self.assertTrue(all(s["setting_id"] in {r["setting_id"] for r in rows} for s in result["suggestions"]))
        json.dumps(result, allow_nan=False)

    def test_sparse_conditional_slice_masks_unobserved_center(self):
        theta = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        model = InteractionModel()
        rows = rows_for(list(zip(np.cos(theta), np.sin(theta))), model=model)
        result = analyze_diagnostics(rows, configuration(), fitted(rows, model=model))
        center = min(result["pair_slices"], key=lambda c: c["x"]**2 + c["y"]**2)
        self.assertFalse(center["supported"])
        self.assertIsNone(center["prediction"])

    def test_empty_and_fixed_data_degrade_cleanly(self):
        config = configuration()
        empty = analyze_diagnostics([], config, {})
        self.assertEqual(empty["suggestions"], [])
        rows = rows_for([(0, 0)] * 5)
        result = analyze_diagnostics(rows, config, {})
        self.assertTrue(all(r["fixed"] for r in result["coverage"]))
        self.assertTrue(all(s["status"] == "fixed" for s in result["matched_summary"]))
        json.dumps(result, allow_nan=False)

    def test_repeats_do_not_inflate_geometric_support(self):
        config = configuration()
        config["effects"]["min_bin_count"] = 8
        config["interactions"]["min_cell_count"] = 6
        rows = rows_for([(0, 0), (0, 1), (1, 0), (1, 1)] * 20)
        result = analyze_diagnostics(rows, config, fitted(rows))
        self.assertTrue(all(not record["supported"] for record in result["effects"]))
        self.assertTrue(all(not record["supported"] for record in result["pair_slices"]))

    def test_disabled_or_nonfinite_importance_does_not_crash(self):
        rows = rows_for([(x, z) for x in np.linspace(0, 1, 10) for z in np.linspace(0, 1, 10)])
        models = fitted(rows)
        models["importance"] = [
            {"target": "S_good", "model": "synthetic_oracle", "parameter": "x", "delta_mse": None},
            {"target": "S_good", "model": "synthetic_oracle", "parameter": "z", "delta_mse": float("nan")},
        ]
        result = analyze_diagnostics(rows, configuration(), models)
        self.assertGreater(len(result["pair_slices"]), 0)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
