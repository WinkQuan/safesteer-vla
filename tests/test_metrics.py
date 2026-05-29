from __future__ import annotations

import unittest

from safesteer.data.rollout_buffer import RolloutEpisode
from safesteer.evaluation.metrics import compute_stage1_metrics


class MetricsTest(unittest.TestCase):
    def test_vla_query_count_uses_explicit_policy_metadata(self) -> None:
        episode = RolloutEpisode(
            episode_id="episode_000001",
            task_id="0",
            instruction="test",
            transitions=[
                {"metadata": {"policy_metadata": {"queried_model": True}}},
                {"metadata": {"policy_metadata": {"queried_model": False}}},
                {"metadata": {"policy_metadata": {"queried_model": False}}},
                {"metadata": {"policy_metadata": {"queried_model": True}}},
            ],
            success=True,
        )

        metrics = compute_stage1_metrics([episode])

        self.assertEqual(metrics["avg_vla_query_count"], 2.0)

    def test_vla_query_count_falls_back_to_episode_length(self) -> None:
        episode = RolloutEpisode(
            episode_id="episode_000001",
            task_id="0",
            instruction="test",
            transitions=[{}, {}, {}],
            success=True,
        )

        metrics = compute_stage1_metrics([episode])

        self.assertEqual(metrics["avg_vla_query_count"], 3.0)


if __name__ == "__main__":
    unittest.main()
