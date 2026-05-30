from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.visualization.safesteer_report import (
    build_safesteer_report,
    load_safesteer_eval,
    write_safesteer_report,
)


class SafeSteerReportTest(unittest.TestCase):
    def test_loader_and_html_report_include_expected_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            eval_dir = Path(tmpdir)
            _write_eval_dir(eval_dir)

            data = load_safesteer_eval(eval_dir)
            html = build_safesteer_report(data)
            output = write_safesteer_report(data, eval_dir / "safesteer_report.html")

        self.assertEqual(data["metrics"]["num_episodes"], 1)
        self.assertEqual(len(data["episodes"]), 1)
        self.assertEqual(len(data["decisions"]), 2)
        self.assertTrue(output.name.endswith(".html"))
        self.assertIn("SafeSteer Eval Report", html)
        self.assertIn("Summary", html)
        self.assertIn("Episode Table", html)
        self.assertIn("Candidate Selection Histogram", html)
        self.assertIn("Episode Timelines", html)
        self.assertIn("Risk Filtering Diagnostics", html)
        self.assertIn("Suspicious Decisions", html)
        self.assertIn("50.0%", html)

    def test_missing_required_files_raise_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            eval_dir = Path(tmpdir)
            (eval_dir / "metrics.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(FileNotFoundError, "episode_summary.csv"):
                load_safesteer_eval(eval_dir)

    def test_html_escapes_instruction_and_failure_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            eval_dir = Path(tmpdir)
            _write_eval_dir(
                eval_dir,
                instruction="<script>alert(1)</script>",
                failure_reason='bad "reason" <x>',
            )

            html = build_safesteer_report(load_safesteer_eval(eval_dir))

        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)
        self.assertIn("bad &quot;reason&quot; &lt;x&gt;", html)
        self.assertNotIn("<script>alert(1)</script>", html)

    def test_empty_decisions_generate_warning_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            eval_dir = Path(tmpdir)
            _write_eval_dir(eval_dir, decisions=[])

            data = load_safesteer_eval(eval_dir)
            html = build_safesteer_report(data)

        self.assertEqual(data["decisions"], [])
        self.assertIn("No decisions found.", html)
        self.assertIn("No candidate histogram data.", html)


def _write_eval_dir(
    eval_dir: Path,
    instruction: str = "pick up the black bowl",
    failure_reason: str = "",
    decisions: list[dict] | None = None,
) -> None:
    metrics = {
        "success_rate": 0.5,
        "num_episodes": 1,
        "num_transitions": 2 if decisions is None else len(decisions),
        "fallback_rate": 0.5,
        "base_selected_rate": 0.5,
        "avg_predicted_risk": 0.2,
        "selected_candidate_histogram": {"0": 1, "1": 1},
    }
    (eval_dir / "metrics.json").write_text(
        json.dumps(metrics, sort_keys=True),
        encoding="utf-8",
    )
    with (eval_dir / "episode_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "episode_id",
                "task_id",
                "success",
                "length",
                "total_reward",
                "failure_reason",
                "fallback_count",
                "base_selected_count",
                "avg_decision_latency_ms",
                "avg_predicted_success",
                "avg_predicted_risk",
                "avg_predicted_lang_consistency",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "episode_id": "episode_000001",
                "task_id": "0",
                "success": "False",
                "length": "2",
                "total_reward": "0.0",
                "failure_reason": failure_reason,
                "fallback_count": "1",
                "base_selected_count": "1",
                "avg_decision_latency_ms": "10.0",
                "avg_predicted_success": "0.8",
                "avg_predicted_risk": "0.2",
                "avg_predicted_lang_consistency": "0.4",
            }
        )
    if decisions is None:
        decisions = [
            _decision(0, 0, False, instruction=instruction, failure_reason=""),
            _decision(1, 1, True, instruction=instruction, failure_reason=failure_reason),
        ]
    with (eval_dir / "decisions.jsonl").open("w", encoding="utf-8") as file:
        for decision in decisions:
            file.write(json.dumps(decision, sort_keys=True) + "\n")


def _decision(
    t: int,
    selected_id: int,
    fallback: bool,
    instruction: str,
    failure_reason: str,
) -> dict:
    candidates = [
        {
            "candidate_id": 0,
            "source": "base",
            "success_prob": 0.8,
            "risk_prob": 0.2,
            "lang_consistency_prob": 0.4,
            "score": 0.8,
            "selected": selected_id == 0,
            "passed_risk_filter": not fallback,
        },
        {
            "candidate_id": 1,
            "source": "perturbation",
            "success_prob": 0.7,
            "risk_prob": 0.9 if fallback else 0.1,
            "lang_consistency_prob": 0.5,
            "score": 0.6,
            "selected": selected_id == 1,
            "passed_risk_filter": not fallback,
        },
    ]
    return {
        "episode_id": "episode_000001",
        "task_id": "0",
        "t": t,
        "instruction": instruction,
        "success": False,
        "failure_reason": failure_reason,
        "decision_latency_ms": 12.0 + t,
        "decision": {
            "selected_candidate": selected_id,
            "fallback": fallback,
            "fallback_reason": "all_candidates_above_risk_threshold" if fallback else None,
            "filtered_candidate_count": 2 if fallback else 0,
            "candidates": candidates,
        },
    }


if __name__ == "__main__":
    unittest.main()
