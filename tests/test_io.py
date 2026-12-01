import json
from pathlib import Path
import tempfile
import unittest

from offline_scan.io import load_config, load_data, parameter_values_from_directory, write_csv, write_json
from scan_state_resolved import discover_datasets, dataset_output_path

ROOT = Path(__file__).resolve().parents[1]


class InputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = load_config(ROOT / "analysis_config.json")
        self.parameters = {p["name"]: i + 1 for i, p in enumerate(self.config["parameters"])}
        self.base = dict(self.parameters, initial_count=500, good_count=300,
                         lost_count=100, f1_like_count=100, S_good=.6,
                         loss_rate=.2, depump_rate=.2, S_purity=.75,
                         S_fisher=2.0, status="completed")

    def tearDown(self):
        self.temp.cleanup()

    def summary(self, rows, name="scan_summary.csv"):
        path = self.root / name
        write_csv(path, rows)
        return path

    def test_derived_scores_and_count_consistency(self):
        rows, audit = load_data([self.summary([self.base])], [], self.config)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["S_total"], .8)
        self.assertEqual(rows[0]["retained_count"], 400)
        self.assertAlmostEqual(rows[0]["S_purity"], .75)
        self.assertEqual(audit["invalid_rows"], [])

    def test_repeated_settings_are_retained(self):
        first = dict(self.base, dataset_dir="raw/acquisition_a")
        second = dict(self.base, dataset_dir="raw/acquisition_b")
        rows, audit = load_data([self.summary([first, second])], [], self.config)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["setting_id"], rows[1]["setting_id"])
        self.assertNotEqual(rows[0]["row_id"], rows[1]["row_id"])
        self.assertEqual(audit["unique_settings"], 1)

    def test_identical_rows_without_source_identity_preserved(self):
        rows, _ = load_data([self.summary([self.base, self.base])], [], self.config)
        self.assertEqual(len(rows), 2)

    def test_scores_and_summary_same_source_only_once(self):
        path = self.root / "results" / "1_2_3_4_5_6_7_8__1" / "scores.json"
        write_json(path, self.base)
        row = dict(self.base, dataset_dir="raw/acquisition_a", scores_path=str(path))
        rows, audit = load_data([self.summary([row])], [path.parent.parent], self.config)
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(audit["duplicate_sources"]), 1)

    def test_recursive_json_with_provenance(self):
        path = self.root / "results" / "opaque_run" / "scores.json"
        scores = {k: v for k, v in self.base.items() if k not in self.parameters}
        write_json(path, scores)
        write_json(path.with_name("provenance.json"), dict(self.parameters, dataset_dir="/data/run_a", batch_id="day_a"))
        rows, audit = load_data([], [path.parent.parent], self.config)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["batch_id"], "day_a")
        self.assertEqual(audit["missing_batches"], 0)

    def test_counts_missing_rates_still_usable(self):
        row = {k: v for k, v in self.base.items()
               if k not in ("initial_count", "good_count", "lost_count", "f1_like_count")}
        rows, audit = load_data([self.summary([row])], [], self.config)
        self.assertEqual(len(rows), 1)
        self.assertEqual(audit["missing_counts"], 1)
        self.assertIsNone(rows[0]["initial_count"])

    def test_zero_survivors_has_no_purity(self):
        row = dict(self.base, good_count=0, lost_count=500, f1_like_count=0,
                   S_good=0, loss_rate=1, depump_rate=0, S_purity=None, S_fisher=None)
        rows, _ = load_data([self.summary([row])], [], self.config)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["S_total"], 0)
        self.assertIsNone(rows[0]["S_purity"])

    def test_count_contradiction_rejected(self):
        rows, audit = load_data([self.summary([dict(self.base, good_count=250)])], [], self.config)
        self.assertEqual(rows, [])
        self.assertEqual(len(audit["invalid_rows"]), 1)

    def test_retained_count_above_initial_rejected(self):
        row = dict(self.parameters, initial_count=500, retained_count=600, S_fisher=2)
        rows, audit = load_data([self.summary([row])], [], self.config)
        self.assertEqual(rows, [])
        self.assertIn("retained_count", audit["invalid_rows"][0]["reason"])

    def test_unconverged_fit_excludes_only_fisher(self):
        path = self.root / "results" / "1_2_3_4_5_6_7_8__1" / "scores.json"
        write_json(path, dict(self.base, gaussian_mixture={"converged": False, "S_fisher": 2}))
        rows, audit = load_data([], [path.parent.parent], self.config)
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]["S_fisher"])
        self.assertEqual(rows[0]["fisher_fit_status"], "not_converged")
        self.assertEqual(rows[0]["S_good"], .6)
        self.assertEqual(audit["target_exclusions"][0]["target"], "S_fisher")

    def test_summary_only_convergence_unknown(self):
        rows, audit = load_data([self.summary([self.base])], [], self.config)
        self.assertEqual(rows[0]["fisher_fit_status"], "unknown")
        self.assertEqual(rows[0]["S_fisher"], 2)
        self.assertEqual(audit["unknown_fisher_convergence"], 1)

    def test_flat_summary_convergence_false(self):
        rows, audit = load_data([self.summary([dict(self.base, gaussian_mixture_converged=False)])], [], self.config)
        self.assertIsNone(rows[0]["S_fisher"])
        self.assertEqual(len(audit["target_exclusions"]), 1)

    def test_failed_fisher_csv_json_disagreement_does_not_drop_other_targets(self):
        path = self.root / "results" / "1_2_3_4_5_6_7_8__1" / "scores.json"
        write_json(path, dict(self.base, S_fisher=99, gaussian_mixture={"converged": False}))
        row = dict(self.base, dataset_dir="/data/acquisition", scores_path=str(path))
        rows, audit = load_data([self.summary([row])], [path.parent.parent], self.config)
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]["S_fisher"])
        self.assertEqual(rows[0]["S_good"], .6)
        self.assertEqual(audit["invalid_rows"], [])

    def test_bad_config_has_field_specific_errors(self):
        for change, expected in [
            ({"validation": {"folds": 1, "min_samples": 30, "min_groups": 3}}, "validation.folds"),
            ({"ridge_alphas": []}, "ridge_alphas"),
            ({"effects": dict(self.config["effects"], bootstrap_quantiles=[.9, .1])}, "bootstrap_quantiles"),
        ]:
            with self.subTest(expected=expected):
                path = self.root / "bad_config.json"
                write_json(path, dict(self.config, **change))
                with self.assertRaisesRegex(ValueError, expected):
                    load_config(path)

    def test_config_allows_disabling_permutation_importance(self):
        path = self.root / "no_importance_config.json"
        write_json(path, dict(self.config, importance_repeats=0))
        self.assertEqual(load_config(path)["importance_repeats"], 0)

    def test_acquisition_id_stable_across_csv_and_json_route(self):
        path = self.root / "results" / "1_2_3_4_5_6_7_8__1" / "scores.json"
        row = dict(self.base, dataset_dir="/data/acquisition_a", scores_path=str(path))
        write_json(path, row)
        via_csv, _ = load_data([self.summary([row])], [], self.config)
        via_json, _ = load_data([], [path.parent.parent], self.config)
        self.assertEqual(via_csv[0]["row_id"], via_json[0]["row_id"])

    def test_missing_parameter_rejected_not_imputed(self):
        rows, audit = load_data([self.summary([dict(self.base, power="bad")])], [], self.config)
        self.assertEqual(rows, [])
        self.assertIn("power", audit["invalid_rows"][0]["reason"])

    def test_failed_and_empty_initial_records_rejected(self):
        rows, audit = load_data([self.summary([dict(self.base, status="failed"), dict(self.base, initial_count=0)])], [], self.config)
        self.assertEqual(rows, [])
        self.assertEqual(len(audit["invalid_rows"]), 2)

    def test_metadata_preserves_explicit_batch(self):
        row = dict(self.base, dataset_dir="raw/run_a")
        meta = self.summary([{"dataset_dir": "raw/run_a", "batch_id": "batch-01", "timing_version": "200ns_fwhm"}], "meta.csv")
        rows, _ = load_data([self.summary([row])], [], self.config, [meta])
        self.assertEqual(rows[0]["batch_id"], "batch-01")
        self.assertEqual(rows[0]["timing_version"], "200ns_fwhm")

    def test_metadata_identity_conflict_rejected(self):
        row = dict(self.base, dataset_dir="raw/run_a", batch_id="first")
        meta = self.summary([{"dataset_dir": "raw/run_a", "batch_id": "second"}], "meta.csv")
        rows, audit = load_data([self.summary([row])], [], self.config, [meta])
        self.assertEqual(rows, [])
        self.assertIn("metadata", audit["invalid_rows"][0]["reason"])

    def test_csv_and_scores_conflict_not_silently_overwritten(self):
        path = self.root / "results" / "1_2_3_4_5_6_7_8__1" / "scores.json"
        write_json(path, dict(self.base, S_fisher=99))
        row = dict(self.base, dataset_dir="raw/acquisition_a", scores_path=str(path))
        rows, audit = load_data([self.summary([row])], [path.parent.parent], self.config)
        self.assertEqual(rows, [])
        self.assertIn("冲突", audit["invalid_rows"][0]["reason"])

    def test_directories_support_scientific_notation(self):
        parsed = parameter_values_from_directory("1e0_2_3_4_5_6_7_8__1", self.config)
        self.assertEqual(parsed, self.parameters)
        self.assertIsNone(parameter_values_from_directory("random_folder", self.config))

    def test_scanner_preserves_repeats_and_cross_root_collisions(self):
        a = self.root / "batch_a"
        b = self.root / "batch_b"
        a.mkdir(); b.mkdir()
        for root, suffix in [(a, "1"), (a, "2"), (b, "1")]:
            (root / f"1_2_3_4_5_6_7_8__{suffix}").mkdir()
        found = discover_datasets([a, b])
        self.assertEqual(len(found), 3)
        outputs = [str(dataset_output_path(self.root / "output", path)) for _, path in found]
        self.assertEqual(len(set(outputs)), 3)
        self.assertEqual(len(discover_datasets([a, b], deduplicate=True)), 1)

    def test_scanner_limits_small_scan_without_changing_order(self):
        for index in range(4):
            (self.root / f"1_2_3_4_5_6_7_8__{index}").mkdir()
        found = discover_datasets([self.root])
        limited = discover_datasets([self.root], max_datasets=2)
        self.assertEqual(limited, found[:2])

    def test_scanner_accepts_independent_six_parameter_config(self):
        six_config = load_config(ROOT / "analysis_config_6.json")
        (self.root / "1_2_3_4_5_6__0").mkdir()
        (self.root / "1_2_3_4_5_6_7_8__0").mkdir()
        found = discover_datasets([self.root], config=six_config)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0][0], (1, 2, 3, 4, 5, 6))
        default_found = discover_datasets([self.root])
        self.assertEqual(len(default_found), 1)
        self.assertEqual(default_found[0][0], (1, 2, 3, 4, 5, 6, 7, 8))

    def test_json_writer_exports_nonfinite_as_null(self):
        path = self.root / "x.json"
        write_json(path, {"value": float("nan")})
        self.assertIsNone(json.loads(path.read_text())["value"])


if __name__ == "__main__":
    unittest.main()
