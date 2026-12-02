import unittest

from offline_scan.description import describe_data


class DescriptionTests(unittest.TestCase):
    def test_short_aggregate_description_excludes_source_records(self):
        rows = []
        for setting, total in (("a", [0.5, 0.6, 0.7, 0.8]), ("b", [0.2, 0.4, 0.6, 0.8])):
            for index, score in enumerate(total):
                rows.append({
                    "setting_id": setting,
                    "x": float(setting == "b"),
                    "z": float(setting == "b"),
                    "S_total": score,
                    "S_fisher": 1.0 + index * 0.1,
                    "dataset_dir": "/private/acquisition/raw-data",
                    "row_id": "secret-row",
                })
        config = {
            "parameters": [{"name": "x"}, {"name": "z"}],
            "targets": [{"name": "S_total"}, {"name": "S_fisher"}],
        }
        audit = {
            "invalid_rows": [{"source": "/private/acquisition/bad-row", "reason": "invalid"}],
            "target_exclusions": [{"source": "/private/acquisition/fit", "target": "S_fisher"}],
            "unknown_fisher_convergence": 1,
        }
        text = describe_data(rows, audit, config)
        self.assertIn("有效实验8组", text)
        self.assertIn("共2种参数设置", text)
        self.assertIn("其中2种设置有重复", text)
        self.assertIn("输入时排除1组", text)
        self.assertIn("同参数重复实验", text)
        self.assertIn("r=1", text)
        self.assertIn("明确未收敛并排除1组", text)
        self.assertNotIn("/private", text)
        self.assertNotIn("secret-row", text)
        self.assertLessEqual(len(text.splitlines()), 10)
        self.assertLess(len(text), 1500)


if __name__ == "__main__":
    unittest.main()
