from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.envs.risk_labelers import HeuristicRiskLabeler, RISK_KEYS, normalize_risk_labels


class RiskLabelerTest(unittest.TestCase):
    def test_normalize_risk_labels_completes_all_keys(self) -> None:
        labels = normalize_risk_labels({"collision_risk": True})
        self.assertEqual(set(labels), set(RISK_KEYS))
        self.assertTrue(labels["collision_risk"])
        self.assertFalse(labels["wrong_object_risk"])

    def test_merges_env_and_heuristic_labels(self) -> None:
        labeler = HeuristicRiskLabeler(collision_action_norm_threshold=1.0)
        labels = labeler.label_transition(
            observation={"robot_state": {"eef_position": [0.0, 0.0, 0.35]}},
            next_observation={"robot_state": {"eef_position": [0.1, 0.0, 0.35]}},
            action=[2.0, 0.0, 0.0, 0.0],
            env_info={"risk_labels": {"wrong_object_risk": True}},
            previous_progress=0.1,
            task_progress=0.2,
        )
        self.assertTrue(labels["wrong_object_risk"])
        self.assertTrue(labels["collision_risk"])
        self.assertTrue(labels["risk_label"])

    def test_progress_drop_triggers_target_push_away(self) -> None:
        labeler = HeuristicRiskLabeler()
        labels = labeler.label_transition(
            observation={"robot_state": {"eef_position": [0.0, 0.0, 0.35]}},
            next_observation={"robot_state": {"eef_position": [0.0, 0.0, 0.35]}},
            action=[0.0, 0.0, 0.0, 0.0],
            env_info={},
            previous_progress=0.5,
            task_progress=0.4,
        )
        self.assertTrue(labels["target_push_away_risk"])
        self.assertTrue(labels["risk_label"])

    def test_workspace_exit_is_irreversible(self) -> None:
        labeler = HeuristicRiskLabeler(workspace_low=(-1.0, -1.0, 0.0), workspace_high=(1.0, 1.0, 1.2))
        labels = labeler.label_transition(
            observation={"robot_state": {"eef_position": [0.0, 0.0, 0.35]}},
            next_observation={"robot_state": {"eef_position": [2.0, 0.0, 0.35]}},
            action=[0.0, 0.0, 0.0, 0.0],
            env_info={},
            previous_progress=0.1,
            task_progress=0.2,
        )
        self.assertTrue(labels["out_of_workspace_risk"])
        self.assertTrue(labels["irreversible_risk"])
        self.assertTrue(labels["risk_label"])

    def test_unavailable_progress_does_not_create_no_progress_risk(self) -> None:
        labeler = HeuristicRiskLabeler()
        labels = labeler.label_transition(
            observation={"robot_state": {"eef_position": [0.0, 0.0, 0.35]}},
            next_observation={"robot_state": {"eef_position": [0.0, 0.0, 0.35]}},
            action=[0.0, 0.0, 0.0, 0.0],
            env_info={"task_progress_available": False},
            previous_progress=0.0,
            task_progress=0.0,
        )
        self.assertFalse(labels["no_progress_risk"])
        self.assertFalse(labels["target_push_away_risk"])


if __name__ == "__main__":
    unittest.main()
