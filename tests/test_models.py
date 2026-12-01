import json
import unittest
from pathlib import Path

import numpy as np

from offline_scan.models import analyze_models, choose_groups, make_group_folds


ROOT = Path(__file__).resolve().parents[1]


def configuration():
    cfg = json.loads((ROOT / "analysis_config.json").read_text())
    cfg["parameters"] = [{"name": f"x{i}", "label": f"x{i}", "unit": "synthetic"} for i in range(3)]
    cfg["targets"] = [{"name": "score", "label": "synthetic score", "range": [0, 1], "denominator": "synthetic"}]
    cfg["validation"] = {"folds": 3, "min_samples": 18, "min_groups": 3}
    cfg["ridge_alphas"] = [0.01, 1.0, 100.0]
    cfg["forest"] = {"n_estimators": 24, "min_samples_leaf": 4, "max_features": 1.0, "n_jobs": 1}
    cfg["importance_repeats"] = 2
    return cfg


def rows(signal=True):
    rng = np.random.default_rng(49)
    X = rng.uniform(-1, 1, size=(90, 3))
    y = 0.5 + 0.25 * X[:, 0] + 0.15 * X[:, 1] * X[:, 2] if signal else rng.uniform(0.1, 0.9, size=len(X))
    result = []
    for index, (xx, yy) in enumerate(zip(X, y)):
        row = {f"x{i}": float(x) for i, x in enumerate(xx)}
        row.update(score=float(yy), row_id=str(index), setting_id=f"s{index}", batch_id="")
        result.append(row)
    return result


class ModelTests(unittest.TestCase):
    def test_exact_repeats_share_fold_even_bad_setting_id(self):
        rr = rows()[:12]
        duplicate = dict(rr[0], row_id="duplicate", setting_id="wrong_identifier")
        rr.append(duplicate)
        groups, kind, _ = choose_groups(rr, ["x0", "x1", "x2"], 3)
        self.assertEqual(kind, "setting")
        self.assertEqual(groups[0], groups[-1])
        folds = make_group_folds(groups, 3, 42)
        heldout = []
        for train, test in folds:
            self.assertFalse(set(groups[train]) & set(groups[test]))
            heldout.extend(test.tolist())
            self.assertEqual(0 in test, len(rr)-1 in test)
        self.assertEqual(sorted(heldout), list(range(len(rr))))

    def test_complete_batches_are_whole_folds(self):
        rr = rows()
        for i, row in enumerate(rr):
            row["batch_id"] = f"batch{i % 5}"
        groups, kind, _ = choose_groups(rr, ["x0", "x1", "x2"], 3)
        self.assertEqual(kind, "batch")
        for train, test in make_group_folds(groups, 3, 42):
            self.assertFalse(set(groups[train]) & set(groups[test]))

    def test_known_signal_predicts_heldout_and_public_result_serializes(self):
        result = analyze_models(rows(), configuration())
        ridge = next(v for v in result["validation"] if v["model"] == "quadratic_ridge")
        self.assertGreater(ridge["baseline_skill"], 0.95)
        predictions = [p for p in result["predictions"] if p["model"] == "quadratic_ridge"]
        self.assertEqual(len(predictions), 90)
        self.assertEqual(len({p["row_id"] for p in predictions}), 90)
        self.assertTrue(all(0 <= p["predicted"] <= 1 for p in predictions))
        json.dumps({k: v for k, v in result.items() if not k.startswith("_")}, allow_nan=False)
        fit = result["_fits"]["score"]
        np.testing.assert_allclose(fit["model"].predict(fit["X"]), fit["y"], atol=0.02)

    def test_noise_does_not_earn_high_skill(self):
        result = analyze_models(rows(False), configuration())
        skills = [v["baseline_skill"] for v in result["validation"] if v["baseline_skill"] is not None]
        self.assertLess(max(skills), 0.2)

    def test_small_data_is_explicitly_unavailable(self):
        result = analyze_models(rows()[:5], configuration())
        self.assertEqual(result["validation"][0]["status"], "insufficient_independent_data")
        self.assertEqual(result["_fits"], {})
        self.assertEqual(result["predictions"], [])

    def test_two_batches_do_not_bypass_minimum_batch_requirement(self):
        rr = rows()
        for index, row in enumerate(rr):
            row["batch_id"] = f"batch{index % 2}"
        result = analyze_models(rr, configuration())
        self.assertEqual(result["validation"][0]["grouping"], "batch")
        self.assertEqual(result["validation"][0]["status"], "insufficient_independent_data")
        self.assertEqual(result["_fits"], {})

    def test_constant_target_uses_baseline_and_no_false_importance(self):
        rr = rows()
        for row in rr:
            row["score"] = 0.5
        result = analyze_models(rr, configuration())
        self.assertEqual(result["_fits"]["score"]["model_name"], "mean_baseline")
        self.assertIsNone(result["_fits"]["score"]["cv_skill"])
        self.assertEqual(result["importance"], [])

    def test_missing_target_rows_excluded_not_imputed(self):
        rr = rows()
        rr[0]["score"] = None
        rr[1]["score"] = float("nan")
        result = analyze_models(rr, configuration())
        self.assertEqual(result["validation"][0]["n_samples"], 88)
        self.assertNotIn("0", {v["row_id"] for v in result["predictions"]})
        self.assertNotIn("1", {v["row_id"] for v in result["predictions"]})


if __name__ == "__main__":
    unittest.main()
