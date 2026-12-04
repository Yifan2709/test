import tempfile
import unittest
from pathlib import Path

from scan_filelist import entry_config, parse_filelist, parse_fixed
from offline_scan.io import load_config, parameter_values_from_directory


ROOT = Path(__file__).resolve().parents[1]


class FilelistTests(unittest.TestCase):
    def setUp(self):
        self.base = load_config(ROOT / "analysis_config.json")

    def test_parse_mixed_counts_paths_and_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Filelist.list"
            path.write_text(
                "# comment\n"
                "'scan one' -param=5 -params='frequency,power,strobe_frequency,probe_duty_cycle,pulse_count'\n"
                "scan_two -param=2 -params='power,horizontal_compensation_filed'\n",
                encoding="utf-8",
            )
            entries = parse_filelist(path)
            self.assertEqual([entry["root"] for entry in entries],
                             [Path(directory).joinpath("scan one").resolve(), Path(directory).joinpath("scan_two").resolve()])
            self.assertEqual(len(entries[0]["names"]), 5)
            self.assertEqual(entries[1]["names"], ["power", "horizontal_compensation_field"])

    def test_fixed_parameter_filters_or_extends_directory_coordinates(self):
        fixed = parse_fixed(["frequency=8.1"])
        self.assertEqual(fixed, {"frequency": 8.1})
        names = ["frequency", "power"]
        config = entry_config(self.base, names, fixed)
        matching = parameter_values_from_directory("8.1_2.0__1", config)
        self.assertEqual(matching, {"frequency": 8.1, "power": 2.0})
        self.assertIsNone(parameter_values_from_directory("8.2_2.0__1", config))

        extra = entry_config(self.base, ["power"], fixed)
        parsed = parameter_values_from_directory("2.0__1", extra)
        self.assertEqual(parsed, {"power": 2.0, "frequency": 8.1})
        self.assertEqual([p["name"] for p in extra["parameters"]], ["power", "frequency"])

    def test_generated_configuration_is_valid_for_any_parameter_count(self):
        config = entry_config(self.base, ["power", "pulse_count"], {"frequency": 8.1})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            from offline_scan.io import write_json
            write_json(path, config)
            loaded = load_config(path)
        self.assertEqual(len(loaded["parameters"]), 3)
        self.assertEqual(loaded["directory_parameters"], ["power", "pulse_count"])
        self.assertEqual(loaded["fixed_parameters"], {"frequency": 8.1})


if __name__ == "__main__":
    unittest.main()
