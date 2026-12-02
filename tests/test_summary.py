import unittest

from offline_scan.summary import summarize_analysis


class SummaryTests(unittest.TestCase):
    def test_summary_explains_metrics_relationships_and_context(self):
        rows = [
            {"setting_id": str(index), "power": float(index), "pulse_count": float(3 - index),
             "S_total": 0.4 + index * 0.1, "dataset_dir": "/private/raw-data"}
            for index in range(4)
        ]
        config = {
            "parameters": [
                {"name": "power", "label": "探测功率控制量", "unit": "未标定控制单位"},
                {"name": "pulse_count", "label": "脉冲数", "unit": "次"},
            ],
            "targets": [{"name": "S_total", "label": "最终占据比例"}],
        }
        models = {
            "validation": [{"target": "S_total", "model": "random_forest", "selected_exploratory": True,
                            "mse": 0.01, "mae": 0.05, "baseline_skill": 0.85}],
            "importance": [
                {"target": "S_total", "model": "random_forest", "parameter": "power", "delta_mse": 0.004},
                {"target": "S_total", "model": "random_forest", "parameter": "pulse_count", "delta_mse": 0.002},
            ],
        }
        diagnostics = {
            "effects": [
                {"target": "S_total", "parameter": "power", "segment": 0, "supported": True, "local_change": 0.05},
                {"target": "S_total", "parameter": "power", "segment": 0, "supported": True, "local_change": 0.03},
                {"target": "S_total", "parameter": "pulse_count", "segment": 0, "supported": True, "local_change": -0.02},
            ],
            "interaction_summary": [{"target": "S_total", "parameter_a": "power", "parameter_b": "pulse_count",
                                     "status": "exploratory_model_interaction", "interaction_rms": 0.03}],
        }
        text = summarize_analysis(rows, {"invalid_rows": []}, config, models, diagnostics)
        self.assertIn("实验背景", text)
        self.assertIn("S_total=第三张", text)
        self.assertIn("不等于末态F=2幸存率", summarize_analysis(
            rows, {"invalid_rows": []},
            dict(config, targets=[{"name": "S_good", "label": "S_good"}]),
            {"validation": []}, {}))
        self.assertIn("MSE=0.01", text)
        self.assertIn("MSE降低85%", text)
        self.assertIn("power（ΔMSE=0.004，相对重要性67%，最大支持区段累计响应+0.08）", text)
        self.assertIn("pulse_count（ΔMSE=0.002，相对重要性33%，最大支持区段累计响应-0.02）", text)
        self.assertIn("power×pulse_count", text)
        self.assertIn("r=-1", text)
        self.assertNotIn("/private", text)
        self.assertLess(len(text), 3500)
        self.assertLessEqual(len(text.splitlines()), 20)

    def test_baseline_only_result_does_not_claim_parameter_relationships(self):
        rows = [{"setting_id": "a", "x": 1.0, "S_total": 0.5}]
        config = {"parameters": [{"name": "x", "label": "x"}], "targets": [{"name": "S_total"}]}
        models = {"validation": [{"target": "S_total", "model": "mean_baseline",
                                  "selected_exploratory": True, "mse": 0.01, "mae": 0.05, "baseline_skill": 0.0}]}
        text = summarize_analysis(rows, {"invalid_rows": []}, config, models, {})
        self.assertIn("未显示可靠预测增益", text)
        self.assertNotIn("主要预测关联", text)


if __name__ == "__main__":
    unittest.main()
