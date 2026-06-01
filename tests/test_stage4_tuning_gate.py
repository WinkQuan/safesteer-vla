from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from scripts.run_stage4_tuning_gate import (  # noqa: E402
    build_tuning_run_specs,
    summarize_run,
    write_tuning_summary,
)


class Stage4TuningGateTest(unittest.TestCase):
    def test_build_tuning_run_specs_returns_fixed_gate(self) -> None:
        specs = build_tuning_run_specs(
            output_root="outputs/stage4_tuning_gate",
            num_episodes=10,
            seed=11,
        )

        self.assertEqual(
            [spec["run_name"] for spec in specs],
            [
                "base",
                "A_default",
                "B_low_noise",
                "C_strict_filter",
                "D_risk_weighted",
                "E_conservative_margin",
                "F_delta_filter_0.20",
                "G_delta_filter_0.15",
                "H_deviation_penalty",
            ],
        )
        self.assertEqual(specs[0]["mode"], "base")
        self.assertIn("eval.mode=base", specs[0]["overrides"])
        self.assertNotIn("sampler.noise_std=", " ".join(specs[0]["overrides"]))
        self.assertEqual(specs[1]["noise_std"], 0.35)
        self.assertEqual(specs[2]["noise_std"], 0.15)
        self.assertEqual(specs[3]["risk_threshold"], 0.4)
        self.assertEqual(specs[4]["risk_weight"], 2.0)
        self.assertEqual(specs[5]["base_switch_margin"], 0.05)
        self.assertIsNone(specs[5]["max_action_delta"])
        self.assertEqual(specs[6]["max_action_delta"], 0.20)
        self.assertEqual(specs[7]["max_action_delta"], 0.15)
        self.assertEqual(specs[8]["deviation_weight"], 1.0)
        self.assertIn("reranker.base_switch_margin=0.05", specs[5]["overrides"])
        self.assertIn("risk_filter.max_action_delta=0.2", specs[6]["overrides"])
        self.assertIn("reranker.deviation_weight=1.0", specs[8]["overrides"])
        for spec in specs:
            self.assertIn("eval.num_episodes=10", spec["overrides"])
            self.assertIn("env.suite=libero_spatial", spec["overrides"])
            self.assertIn("env.task_ids=[0]", spec["overrides"])
            self.assertIn("run.seed=11", spec["overrides"])

    def test_summarize_and_write_tuning_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            run_dir = root / "A_default"
            run_dir.mkdir()
            _write_metrics(run_dir / "metrics.json")
            spec = build_tuning_run_specs(root, num_episodes=10, seed=11)[1]
            report_path = run_dir / "safesteer_report.html"

            summary = summarize_run(spec, run_dir, report_path)
            write_tuning_summary([summary], root)

            summary_json = json.loads((root / "tuning_summary.json").read_text())
            summary_md = (root / "tuning_summary.md").read_text()

        self.assertEqual(summary["run_name"], "A_default")
        self.assertEqual(summary["mode"], "safesteer")
        self.assertEqual(summary["success_rate"], 0.4)
        self.assertEqual(summary["num_episodes"], 10)
        self.assertEqual(summary["base_switch_margin"], 0.0)
        self.assertEqual(summary["deviation_weight"], 0.0)
        self.assertAlmostEqual(summary["avg_action_delta"], 0.12)
        self.assertEqual(summary_json[0]["report_path"], str(report_path))
        self.assertIn("Stage 4 Tuning Gate Summary", summary_md)
        self.assertIn("A_default", summary_md)
        self.assertIn("40.0%", summary_md)


def _write_metrics(path: Path) -> None:
    metrics = {
        "success_rate": 0.4,
        "num_episodes": 10,
        "num_transitions": 1000,
        "avg_episode_length": 100.0,
        "fallback_rate": 0.1,
        "base_selected_rate": 0.6,
        "non_base_selected_rate": 0.4,
        "avg_filtered_candidate_count": 2.0,
        "avg_action_delta": 0.12,
        "avg_predicted_success": 0.8,
        "avg_predicted_risk": 0.2,
        "failure_reasons": {"timeout": 6},
    }
    path.write_text(json.dumps(metrics, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
