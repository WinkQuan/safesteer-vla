from __future__ import annotations

import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.data.analysis import analyze_rollout_dataset, write_dataset_report


class DatasetAnalysisTest(unittest.TestCase):
    def test_analyze_rollout_dataset_reports_expected_statistics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            raw_root = root / "raw"
            processed_dir = root / "processed"
            _write_episode(raw_root / "base" / "episode_000001.pkl", _episode("episode_000001"))
            _write_episode(
                raw_root / "base" / "episode_000002.pkl",
                _episode("episode_000002", success=False, failure_reason="timeout", length=1),
            )
            _write_manifest(processed_dir, train_rows=2, val_rows=1)

            report = analyze_rollout_dataset(raw_root, processed_dir)
            paths = write_dataset_report(report, processed_dir)

            self.assertEqual(report["num_episodes"], 2)
            self.assertEqual(report["num_transitions"], 3)
            self.assertEqual(report["episode_source_counts"], {"base": 2})
            self.assertEqual(report["transition_source_counts"], {"base": 3})
            self.assertEqual(report["task_counts"], {"0": 2})
            self.assertEqual(report["success_rate"], 0.5)
            self.assertEqual(report["episode_length"]["min"], 1.0)
            self.assertEqual(report["episode_length"]["max"], 2.0)
            self.assertEqual(report["failure_reasons"], {"timeout": 1})
            self.assertAlmostEqual(report["label_positive_rates"]["success_label"], 2 / 3)
            self.assertAlmostEqual(report["label_positive_rates"]["risk_label"], 1 / 3)
            self.assertAlmostEqual(
                report["label_positive_rates"]["lang_consistency_label"], 2 / 3
            )
            self.assertEqual(report["processed"]["num_train_rows"], 2)
            self.assertEqual(report["processed"]["num_val_rows"], 1)
            self.assertTrue(paths["json"].exists())
            self.assertTrue(paths["markdown"].exists())
            self.assertIn("Rollout Dataset Report", paths["markdown"].read_text())

    def test_analyze_rollout_dataset_warns_for_empty_val_and_single_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            raw_root = root / "raw"
            processed_dir = root / "processed"
            _write_episode(
                raw_root / "base" / "episode_000001.pkl",
                _episode("episode_000001", success=True, length=1, include_risk=False),
            )
            _write_manifest(processed_dir, train_rows=1, val_rows=0)

            report = analyze_rollout_dataset(raw_root, processed_dir)

            self.assertIn("Validation split has zero rows.", report["warnings"])
            self.assertIn("success_label has no negative examples.", report["warnings"])
            self.assertIn("risk_label has no positive examples.", report["warnings"])


def _write_episode(path: Path, episode: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(episode, file)


def _write_manifest(processed_dir: Path, train_rows: int, val_rows: int) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "num_rows": train_rows + val_rows,
        "num_train_rows": train_rows,
        "num_val_rows": val_rows,
        "train_path": str(processed_dir / "critic_train.parquet"),
        "val_path": str(processed_dir / "critic_val.parquet"),
    }
    (processed_dir / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _episode(
    episode_id: str,
    success: bool = True,
    failure_reason: str | None = None,
    length: int = 2,
    include_risk: bool = True,
) -> dict:
    transitions = [
        _transition(episode_id, 0, progress=0.2, previous_progress=0.0, risky=False),
    ]
    if length > 1:
        transitions.append(
            _transition(
                episode_id,
                1,
                progress=0.2,
                previous_progress=0.2,
                risky=include_risk,
            )
        )
    return {
        "episode_id": episode_id,
        "task_id": "0",
        "instruction": "pick up the black bowl",
        "success": success,
        "failure_reason": failure_reason,
        "metadata": {"source": "base"},
        "transitions": transitions,
    }


def _transition(
    episode_id: str,
    t: int,
    progress: float,
    previous_progress: float,
    risky: bool,
) -> dict:
    return {
        "episode_id": episode_id,
        "t": t,
        "instruction": "pick up the black bowl",
        "observation": {"robot_state": {"eef_position": [0.0, 0.0, 0.35]}},
        "action": [0.5, 0.0, 0.0, 0.0],
        "action_chunk": [[0.5, 0.0, 0.0, 0.0]],
        "next_observation": {"robot_state": {"eef_position": [0.1, 0.0, 0.35]}},
        "reward": progress,
        "done": False,
        "success": False,
        "risk_labels": {
            "collision_risk": False,
            "wrong_object_risk": False,
            "target_push_away_risk": False,
            "out_of_workspace_risk": False,
            "drop_risk": False,
            "no_progress_risk": risky,
            "irreversible_risk": False,
        },
        "risk_label": risky,
        "task_progress": progress,
        "metadata": {
            "source": "base",
            "previous_task_progress": previous_progress,
            "inference_latency_ms": 10.0 + t,
        },
    }


if __name__ == "__main__":
    unittest.main()
