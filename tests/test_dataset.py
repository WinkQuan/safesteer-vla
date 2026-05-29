from __future__ import annotations

import importlib.util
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

from safesteer.data.dataset import (
    CRITIC_FIELDS,
    flatten_critic_rows,
    load_raw_episodes,
    split_rows_by_episode,
    to_json_safe,
    write_parquet,
)


class DatasetTest(unittest.TestCase):
    def test_flatten_rows_has_expected_fields_and_json(self) -> None:
        rows = flatten_critic_rows([_episode("episode_000001", "base", success=True)])
        self.assertEqual(len(rows), 1)
        self.assertEqual(tuple(rows[0].keys()), CRITIC_FIELDS)
        self.assertTrue(rows[0]["success_label"])
        self.assertTrue(rows[0]["lang_consistency_label"])
        json.loads(rows[0]["observation_json"])
        json.loads(rows[0]["next_observation_json"])
        json.loads(rows[0]["action_json"])
        json.loads(rows[0]["action_chunk_json"])
        json.loads(rows[0]["metadata_json"])

    def test_split_rows_by_episode_is_deterministic(self) -> None:
        episodes = [
            _episode("episode_000001", "base"),
            _episode("episode_000002", "base"),
            _episode("episode_000001", "perturbation"),
            _episode("episode_000002", "perturbation"),
        ]
        rows = flatten_critic_rows(episodes)
        split_a = split_rows_by_episode(rows, train_fraction=0.5, seed=3)
        split_b = split_rows_by_episode(rows, train_fraction=0.5, seed=3)
        self.assertEqual(
            [(row["source"], row["episode_id"]) for row in split_a[0]],
            [(row["source"], row["episode_id"]) for row in split_b[0]],
        )
        self.assertGreater(len(split_a[0]), 0)
        self.assertGreater(len(split_a[1]), 0)

    def test_load_raw_episodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "base"
            path.mkdir()
            with (path / "episode_000001.pkl").open("wb") as file:
                pickle.dump(_episode("episode_000001", "base"), file)
            episodes = load_raw_episodes(tmpdir)
        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0]["episode_id"], "episode_000001")

    def test_to_json_safe_drops_private_payloads(self) -> None:
        safe = to_json_safe(
            {
                "backend": "libero",
                "_libero_raw_obs": {"agentview_image": [[1, 2, 3]]},
                "robot_state": {"eef_position": [0.0, 0.0, 0.35]},
            }
        )
        self.assertNotIn("_libero_raw_obs", safe)
        self.assertEqual(safe["robot_state"]["eef_position"], [0.0, 0.0, 0.35])

    @unittest.skipIf(importlib.util.find_spec("numpy") is None, "numpy is not installed")
    def test_to_json_safe_summarizes_large_numpy_arrays(self) -> None:
        import numpy as np

        safe = to_json_safe({"image": np.zeros((64, 64, 3), dtype=np.uint8)})
        self.assertEqual(safe["image"]["type"], "ndarray")
        self.assertEqual(safe["image"]["shape"], [64, 64, 3])
        self.assertEqual(safe["image"]["dtype"], "uint8")

    @unittest.skipIf(importlib.util.find_spec("pyarrow") is None, "pyarrow is not installed")
    def test_write_parquet_when_pyarrow_available(self) -> None:
        rows = flatten_critic_rows([_episode("episode_000001", "base")])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "critic_train.parquet"
            write_parquet(rows, path)
            self.assertTrue(path.exists())


def _episode(episode_id: str, source: str, success: bool = False) -> dict:
    return {
        "episode_id": episode_id,
        "task_id": "mock_pick_place",
        "instruction": "Move the gripper to complete mock pick place.",
        "success": success,
        "failure_reason": None,
        "metadata": {"source": source},
        "transitions": [
            {
                "episode_id": episode_id,
                "t": 0,
                "instruction": "Move the gripper to complete mock pick place.",
                "observation": {
                    "robot_state": {"eef_position": [0.0, 0.0, 0.35]},
                    "target_position": [0.5, 0.0, 0.35],
                },
                "action": [0.5, 0.0, 0.0, 0.0],
                "action_chunk": [[0.5, 0.0, 0.0, 0.0]],
                "next_observation": {
                    "robot_state": {"eef_position": [0.1, 0.0, 0.35]},
                    "target_position": [0.5, 0.0, 0.35],
                },
                "reward": 0.1,
                "done": False,
                "success": False,
                "risk_labels": {
                    "collision_risk": False,
                    "wrong_object_risk": False,
                    "target_push_away_risk": False,
                    "out_of_workspace_risk": False,
                    "drop_risk": False,
                    "no_progress_risk": False,
                    "irreversible_risk": False,
                },
                "risk_label": False,
                "task_progress": 0.2,
                "metadata": {
                    "source": source,
                    "previous_task_progress": 0.1,
                    "inference_latency_ms": 1.5,
                    "base_action": [0.5, 0.0, 0.0, 0.0],
                    "perturbation": [0.0, 0.0, 0.0, 0.0],
                    "random_action_used": False,
                },
            }
        ],
    }


if __name__ == "__main__":
    unittest.main()
