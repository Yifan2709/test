"""End-to-end checks use only generated values, never experimental data."""
import base64
import contextlib
import csv
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np

import analyze_irregular_scan as cli
from offline_scan import diagnostics, models, report  # Import dependencies before network guard.
from offline_scan.io import load_config, write_csv, write_json


ROOT = Path(__file__).resolve().parents[1]


class ResourceParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []
        self.resources = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img":
            self.images.append(attrs.get("src", ""))
        # Ordinary links to local CSV exports are not render dependencies.
        if "src" in attrs:
            self.resources.append(attrs["src"])
        if tag == "link" and "href" in attrs:
            self.resources.append(attrs["href"])
        if "srcset" in attrs:
            self.resources.append(attrs["srcset"])


class OfflineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.config = load_config(ROOT / "analysis_config.json")
        cls.config["targets"] = [t for t in cls.config["targets"] if t["name"] == "S_good"]
        cls.config["validation"].update(folds=3, min_samples=18, min_groups=3)
        cls.config["ridge_alphas"] = [.01, 1.0]
        cls.config["forest"].update(n_estimators=12, min_samples_leaf=3, n_jobs=1)
        cls.config["importance_repeats"] = 1
        cls.config["effects"].update(bins=3, bootstrap_repeats=3, min_bin_count=4)
        cls.config["interactions"].update(top_pairs=1, bins=3, min_cell_count=3)
        cls.config["suggestions"]["count"] = 2
        cls.config["plots"]["dpi"] = 40
        cls.config_path = cls.root / "config.json"
        write_json(cls.config_path, cls.config)
        cls.names = [p["name"] for p in cls.config["parameters"]]
        # Arbitrary dimensionless values and artificial count outcomes, unrelated
        # to measured atom experiments or the user's historical observations.
        cls.X = np.random.default_rng(901).uniform(0, 1, (60, 8))
        cls.rows = []
        for i, x in enumerate(cls.X):
            good = round(500 * (.2 + .4 * x[0] + .15 * x[1] * x[2]))
            cls.rows.append(dict(zip(cls.names, x), dataset_dir=f"synthetic/run_{i}",
                                 status="completed", initial_count=500,
                                 good_count=good, lost_count=100,
                                 f1_like_count=400 - good, S_fisher=2.0))
        cls.summary = cls.root / "synthetic_summary.csv"
        write_csv(cls.summary, cls.rows)
        cls.output = cls.root / "analysis"
        cls.return_code = cls.invoke(cls.summary, cls.output)

    @classmethod
    def invoke(cls, summary, output, descriptive_only=False):
        argv = ["analyze_irregular_scan.py", "--summary", str(summary),
                "--config", str(cls.config_path), "--output-dir", str(output)]
        if descriptive_only:
            argv.append("--descriptive-only")
        # A network call must fail the test, including implicit requests from
        # dependencies. No subprocess is used, so the guard covers the CLI run.
        with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()), \
                patch("socket.socket.connect", side_effect=AssertionError("network forbidden")) as connect, \
                patch("socket.create_connection", side_effect=AssertionError("network forbidden")) as create:
            result = cli.main()
            if connect.call_count or create.call_count:
                raise AssertionError("An offline analysis attempted a network connection")
            return result

    def test_cli_outputs_and_self_contained_report(self):
        self.assertEqual(self.return_code, 0)
        expected = ("report.html", "experiment_scores.html", "experiment_scores.csv", "parameter_score_summary.csv",
                    "analysis_summary.txt", "data_description.txt", "config_used.json", "data_audit.json",
                    "analysis_rows.csv", "run_manifest.json", "model_results.json",
                    "validation.csv", "predictions.csv", "importance.csv",
                    "diagnostics.json", "fitted_models.joblib")
        for name in expected:
            self.assertTrue((self.output / name).is_file(), name)
        manifest = json.loads((self.output / "run_manifest.json").read_text())
        self.assertFalse(manifest["network_used"])
        self.assertEqual(manifest["analysis_mode"], "exploratory_models")
        summary = (self.output / "analysis_summary.txt").read_text(encoding="utf-8")
        self.assertIn("实验背景", summary)
        self.assertIn("S_good=", summary)
        self.assertIn("主要预测关联", summary)
        self.assertNotIn("synthetic/run_", summary)
        content = (self.output / "report.html").read_text(encoding="utf-8")
        parser = ResourceParser()
        parser.feed(content)
        self.assertGreaterEqual(len(parser.images), 3)
        self.assertTrue(all(v.startswith("data:") for v in parser.resources))
        for src in parser.images:
            header, payload = src.split(",", 1)
            self.assertEqual(header, "data:image/png;base64")
            self.assertTrue(base64.b64decode(payload, validate=True).startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertFalse(re.search(r"@import|url\s*\(", content, flags=re.I))
        self.assertIn('href="experiment_scores.html"', content)
        score_html = (self.output / "experiment_scores.html").read_text(encoding="utf-8")
        self.assertIn("function sortTable", score_html)
        self.assertNotIn("synthetic/run_", score_html)
        with (self.output / "predictions.csv").open(newline="") as stream:
            predictions = list(csv.DictReader(stream))
        self.assertEqual(len(predictions), len(self.X) * 3)
        self.assertTrue(all(0 <= float(r["predicted"]) <= 1 for r in predictions))

    def test_trusted_local_model_roundtrip_and_bounds(self):
        # Only deserialize a file produced locally by this test, never an
        # untrusted externally supplied pickle/joblib file.
        persisted = joblib.load(self.output / "fitted_models.joblib")
        fitted = persisted["S_good"]
        self.assertEqual(fitted["parameter_names"], self.names)
        model = fitted["model"]
        probe = np.vstack((self.X, np.full((1, 8), -1e6), np.full((1, 8), 1e6)))
        predictions = model.predict(probe)
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue(((predictions >= 0) & (predictions <= 1)).all())
        path = self.root / "roundtrip.joblib"
        joblib.dump(persisted, path)
        loaded = joblib.load(path)
        np.testing.assert_array_equal(loaded["S_good"]["model"].predict(probe), predictions)

    def test_refuses_nonempty_output_without_overwrite(self):
        manifest = self.output / "run_manifest.json"
        previous = manifest.read_bytes()
        with self.assertRaisesRegex(ValueError, "非空"):
            self.invoke(self.summary, self.output)
        self.assertEqual(manifest.read_bytes(), previous)

    def test_descriptive_only_mode_trains_no_models(self):
        output = self.root / "descriptive_analysis"
        with patch("offline_scan.models.analyze_models", side_effect=AssertionError("model training forbidden")):
            self.assertEqual(self.invoke(self.summary, output, descriptive_only=True), 0)
        self.assertTrue((output / "data_description.txt").is_file())
        self.assertTrue((output / "experiment_scores.html").is_file())
        for name in ("analysis_summary.txt", "model_results.json", "validation.csv", "predictions.csv", "importance.csv", "fitted_models.joblib"):
            self.assertFalse((output / name).exists(), name)
        manifest = json.loads((output / "run_manifest.json").read_text())
        self.assertEqual(manifest["analysis_mode"], "descriptive_only")
        description = (output / "data_description.txt").read_text(encoding="utf-8")
        self.assertIn("仅为聚合统计", description)
        self.assertNotIn("synthetic/run_", description)
        content = (output / "report.html").read_text(encoding="utf-8")
        self.assertIn("数据分布简述", content)
        for heading in ("留出数据验证", "参数重要性", "一维模型响应", "双参数切片", "值得复测"):
            self.assertNotIn(heading, content)

    def test_tiny_input_still_reports_without_model_claims(self):
        path = self.root / "tiny_summary.csv"
        write_csv(path, self.rows[:4])
        output = self.root / "tiny_analysis"
        self.assertEqual(self.invoke(path, output), 0)
        self.assertTrue((output / "report.html").is_file())
        self.assertFalse((output / "fitted_models.joblib").exists())
        results = json.loads((output / "model_results.json").read_text())
        self.assertEqual(results["predictions"], [])
        self.assertEqual(results["importance"], [])
        self.assertTrue(results["validation"])
        self.assertTrue(all(r["status"] == "insufficient_independent_data" for r in results["validation"]))
        self.assertTrue(all(r.get("baseline_skill") is None for r in results["validation"]))


if __name__ == "__main__":
    unittest.main()
