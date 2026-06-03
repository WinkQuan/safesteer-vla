from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.utils.config import apply_overrides, dump_yaml, load_config


class ConfigLoadingTest(unittest.TestCase):
    def test_stage1_config_loads(self) -> None:
        config = load_config(ROOT / "configs/experiment/stage1_openvla_oft_libero.yaml")
        self.assertEqual(config["run"]["name"], "stage1_openvla_oft_libero")
        self.assertEqual(config["env"]["backend"], "mock")
        self.assertEqual(config["policy"]["name"], "openvla_oft")

    def test_real_stage2_config_loads(self) -> None:
        config = load_config(ROOT / "configs/experiment/stage2_collect_rollouts_libero_openvla.yaml")
        self.assertEqual(config["env"]["backend"], "libero")
        self.assertEqual(config["policy"]["backend"], "openvla_oft")
        self.assertFalse(config["data"]["write_processed"])

    def test_stage3_config_loads(self) -> None:
        config = load_config(ROOT / "configs/experiment/stage3_train_critic.yaml")
        self.assertEqual(config["run"]["name"], "stage3_mlp_real_mixed")
        self.assertEqual(config["model"]["hidden_dims"], [256, 256])
        self.assertEqual(config["train"]["loss_weights"]["risk"], 1.0)

    def test_stage4_config_loads(self) -> None:
        config = load_config(ROOT / "configs/experiment/stage4_eval_safesteer_libero_openvla.yaml")
        self.assertEqual(config["run"]["name"], "stage4_safesteer_libero_openvla")
        self.assertEqual(config["eval"]["mode"], "safesteer")
        self.assertEqual(config["sampler"]["num_candidates"], 8)
        self.assertEqual(config["risk_filter"]["risk_threshold"], 0.65)
        self.assertIsNone(config["risk_filter"]["max_action_delta"])
        self.assertFalse(config["risk_filter"]["keep_base_candidate"])
        self.assertEqual(config["reranker"]["base_switch_margin"], 0.0)
        self.assertEqual(config["reranker"]["deviation_weight"], 0.0)

    def test_stage4_conservative_config_loads(self) -> None:
        config = load_config(
            ROOT / "configs/experiment/stage4_eval_safesteer_conservative_libero_openvla.yaml"
        )
        self.assertEqual(
            config["run"]["name"],
            "stage4_safesteer_conservative_libero_openvla",
        )
        self.assertEqual(config["eval"]["mode"], "safesteer")
        self.assertEqual(config["eval"]["num_episodes"], 10)
        self.assertEqual(config["sampler"]["noise_std"], 0.15)
        self.assertEqual(config["risk_filter"]["risk_threshold"], 0.65)
        self.assertEqual(config["risk_filter"]["max_action_delta"], 0.15)
        self.assertTrue(config["risk_filter"]["keep_base_candidate"])
        self.assertEqual(config["reranker"]["risk_weight"], 1.0)
        self.assertEqual(config["reranker"]["base_switch_margin"], 0.05)
        self.assertEqual(config["reranker"]["deviation_weight"], 1.0)

    def test_dump_round_trip_with_minimal_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "config.yaml"
            dump_yaml({"run": {"seed": 3}, "items": ["a", "b"]}, path)
            loaded = load_config(path)
        self.assertEqual(loaded["run"]["seed"], 3)
        self.assertEqual(loaded["items"], ["a", "b"])

    def test_apply_overrides(self) -> None:
        config = apply_overrides({"rollout": {"num_episodes": 3}}, ["rollout.num_episodes=1"])
        self.assertEqual(config["rollout"]["num_episodes"], 1)


if __name__ == "__main__":
    unittest.main()
