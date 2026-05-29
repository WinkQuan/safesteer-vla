from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.envs.libero_env import LiberoEnv
from safesteer.policies.openvla_oft_policy import OpenVLAOFTPolicy

from scripts.collect_rollouts import _should_write_processed


class PolicyInterfaceTest(unittest.TestCase):
    def test_mock_policy_returns_candidate_chunks(self) -> None:
        policy = OpenVLAOFTPolicy({"backend": "mock", "action_dim": 4, "seed": 1})
        observation = {
            "robot_state": {"eef_position": [0.0, 0.0, 0.35]},
            "target_position": [0.5, 0.0, 0.35],
        }
        policy.reset("move to the target")
        outputs = policy.sample_actions(observation, "move to the target", num_samples=2, horizon=3)

        self.assertEqual(len(outputs["actions"]), 2)
        self.assertEqual(len(outputs["actions"][0]), 3)
        self.assertEqual(len(outputs["actions"][0][0]), 4)
        self.assertTrue(outputs["metadata"]["frozen"])

    def test_mock_env_and_policy_complete_episode_step(self) -> None:
        env = LiberoEnv({"backend": "mock", "max_steps": 5, "seed": 1})
        policy = OpenVLAOFTPolicy({"backend": "mock", "action_dim": 4, "seed": 1})
        observation = env.reset("mock_pick_place")
        instruction = env.get_task_instruction()
        action = policy.sample_actions(observation, instruction, num_samples=1, horizon=1)["actions"][0][0]
        next_observation, reward, done, info = env.step(action)

        self.assertIn("robot_state", next_observation)
        self.assertIsInstance(reward, float)
        self.assertIsInstance(done, bool)
        self.assertIn("risk_labels", info)

    def test_write_processed_flag_defaults_to_true(self) -> None:
        self.assertTrue(_should_write_processed({}))
        self.assertFalse(_should_write_processed({"write_processed": False}))


if __name__ == "__main__":
    unittest.main()
