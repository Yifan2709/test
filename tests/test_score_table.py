import csv
import re
import tempfile
import unittest
from pathlib import Path

from offline_scan.score_table import write_score_tables


class ScoreTableTests(unittest.TestCase):
    def test_sortable_html_and_aggregate_csv(self):
        rows = [
            {"x": 1.0, "S_total": 0.4, "S_fisher": 1.5, "dataset_dir": "/private/a"},
            {"x": 1.0, "S_total": 0.8, "S_fisher": 2.5, "dataset_dir": "/private/b"},
            {"x": 2.0, "S_total": 0.6, "S_fisher": 2.0, "dataset_dir": "/private/c"},
            {"x": 3.0, "S_total": None, "S_fisher": 1.0, "dataset_dir": "/private/d"},
        ]
        config = {"parameters": [{"name": "x", "label": "test x"}]}
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            path = write_score_tables(rows, config, out)
            content = path.read_text(encoding="utf-8")
            with (out / "experiment_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
                full = list(csv.DictReader(stream))
            with (out / "parameter_score_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                summary = list(csv.DictReader(stream))

        self.assertEqual([row["S_total"] for row in full[:3]], ["0.8", "0.6", "0.4"])
        self.assertEqual(full[-1]["S_total"], "")
        self.assertNotIn("dataset_dir", full[0])
        first_x = next(row for row in summary if row["parameter"] == "x" and row["value"] == "1.0")
        self.assertEqual(first_x["n"], "2")
        self.assertAlmostEqual(float(first_x["survival_mean"]), 0.6)
        self.assertAlmostEqual(float(first_x["survival_std"]), 0.2)
        self.assertAlmostEqual(float(first_x["fisher_mean"]), 2.0)
        main_table = re.search(r'<table id="experiment-scores".*?</table>', content, flags=re.S).group(0)
        self.assertLess(main_table.index("<td>0.8</td>"), main_table.index("<td>0.6</td>"))
        self.assertLess(main_table.index("<td>0.6</td>"), main_table.index("<td>0.4</td>"))
        self.assertIn('class="column-sort"', content)
        self.assertIn("function sortTable", content)
        self.assertIn("function applySurvivalFilter", content)
        self.assertIn('data-survival="0.8"', main_table)
        self.assertIn("S total", content)
        self.assertIn("折叠存活率低于", content)
        self.assertIn("展开被折叠的记录", content)
        self.assertIn("按 F=1/F=2 分离度降序", content)
        self.assertNotIn("/private", content)
        self.assertNotRegex(content, r"<script[^>]+src=")


if __name__ == "__main__":
    unittest.main()
