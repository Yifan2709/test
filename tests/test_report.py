import re
import tempfile
import unittest
from pathlib import Path

from offline_scan.report import make_report


class ImportanceReportTests(unittest.TestCase):
    def test_importance_is_sorted_and_colored_within_each_model(self):
        records = [
            {"target": "S_total", "model": "random_forest", "parameter": "low", "delta_mse": 0.1, "permutation_sd": 0.01},
            {"target": "S_total", "model": "random_forest", "parameter": "high", "delta_mse": 0.4, "permutation_sd": 0.04},
            {"target": "S_total", "model": "quadratic_ridge", "parameter": "ridge_low", "delta_mse": 0.001, "permutation_sd": 0.0001},
            {"target": "S_total", "model": "quadratic_ridge", "parameter": "ridge_high", "delta_mse": 0.004, "permutation_sd": 0.0004},
        ]
        rows = [
            {"x": 0.0, "S_total": 0.2, "setting_id": "a"},
            {"x": 1.0, "S_total": 0.4, "setting_id": "b"},
        ]
        config = {
            "parameters": [{"name": "x"}],
            "targets": [{"name": "S_total", "label": "S_total"}],
            "effects": {"bins": 3},
            "suggestions": {"count": 5},
            "plots": {"dpi": 40},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = make_report(
                rows, {"warnings": []},
                {"warnings": [], "validation": [], "predictions": [], "importance": records},
                {"warnings": []}, config, Path(directory),
                {"version": "test", "created_at": "test"},
            )
            content = path.read_text(encoding="utf-8")

        self.assertLess(content.index(">high</td>"), content.index(">low</td>"))
        self.assertLess(content.index(">ridge_high</td>"), content.index(">ridge_low</td>"))

        def style(value):
            match = re.search(r'<td style="([^"]+)">' + re.escape(value) + r'</td>', content)
            self.assertIsNotNone(match, value)
            return match.group(1)

        self.assertEqual(style("0.4"), style("0.004"))
        self.assertEqual(style("0.04"), style("0.0004"))
        self.assertNotEqual(style("0.4"), style("0.1"))
        self.assertNotEqual(style("0.04"), style("0.01"))


if __name__ == "__main__":
    unittest.main()
