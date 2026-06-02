from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.steering.action_sampler import ActionSampler
from safesteer.steering.critic_scorer import CriticScorer
from safesteer.steering.reranker import Reranker
from safesteer.steering.risk_filter import RiskFilter
from safesteer.steering.safesteer_agent import SafeSteerAgent
from safesteer.utils.config import dump_yaml
from scripts.eval_safesteer import _build_agent, _select_base_action


class SteeringTest(unittest.TestCase):
    def test_action_sampler_includes_base_and_is_seed_deterministic(self) -> None:
        policy = _StubPolicy(base_action=[0.2, -0.1, 0.0, 0.5])
        observation = {"robot_state": {"eef_position": [0.0, 0.0, 0.35]}}
        sampler = ActionSampler(
            {"num_candidates": 3, "action_dim": 4, "noise_std": 0.1, "seed": 7}
        )
        repeat_sampler = ActionSampler(
            {"num_candidates": 3, "action_dim": 4, "noise_std": 0.1, "seed": 7}
        )

        first = sampler.sample(policy, observation, "test")
        second = repeat_sampler.sample(policy, observation, "test")

        self.assertEqual(first["candidates"][0]["source"], "base")
        self.assertEqual(first["candidates"][0]["action"], [0.2, -0.1, 0.0, 0.5])
        self.assertEqual(len(first["candidates"]), 3)
        self.assertEqual(first["candidates"], second["candidates"])
        self.assertEqual(policy.num_calls, 2)

    def test_risk_filter_keeps_safe_candidates(self) -> None:
        result = RiskFilter({"risk_threshold": 0.65}).filter(
            [
                {"candidate_id": 0, "risk_prob": 0.2},
                {"candidate_id": 1, "risk_prob": 0.8},
            ]
        )

        self.assertEqual(result["candidate_ids"], [0])
        self.assertEqual(result["filtered_candidate_ids"], [1])
        self.assertFalse(result["fallback"])

    def test_risk_filter_fallback_selects_lowest_risk(self) -> None:
        result = RiskFilter({"risk_threshold": 0.65}).filter(
            [
                {"candidate_id": 0, "risk_prob": 0.9},
                {"candidate_id": 1, "risk_prob": 0.7},
            ]
        )

        self.assertEqual(result["candidate_ids"], [1])
        self.assertTrue(result["fallback"])
        self.assertEqual(result["fallback_reason"], "all_candidates_above_risk_threshold")

    def test_risk_filter_can_keep_high_risk_base_candidate(self) -> None:
        result = RiskFilter(
            {"risk_threshold": 0.65, "keep_base_candidate": True}
        ).filter(
            [
                {"candidate_id": 0, "risk_prob": 0.9, "action_delta": 0.0},
                {"candidate_id": 1, "risk_prob": 0.7, "action_delta": 0.1},
            ]
        )

        self.assertEqual(result["candidate_ids"], [0])
        self.assertEqual(result["filtered_candidate_ids"], [1])
        self.assertEqual(result["risk_filtered_candidate_ids"], [0, 1])
        self.assertFalse(result["fallback"])
        self.assertTrue(result["keep_base_candidate"])

    def test_risk_filter_max_action_delta_filters_non_base_only(self) -> None:
        result = RiskFilter(
            {"risk_threshold": 0.65, "max_action_delta": 0.2}
        ).filter(
            [
                {"candidate_id": 0, "risk_prob": 0.2, "action_delta": 0.0},
                {"candidate_id": 1, "risk_prob": 0.1, "action_delta": 0.3},
            ]
        )

        self.assertEqual(result["candidate_ids"], [0])
        self.assertEqual(result["filtered_candidate_ids"], [1])
        self.assertEqual(result["action_delta_filtered_candidate_ids"], [1])
        self.assertFalse(result["fallback"])

    def test_risk_filter_keeps_base_despite_action_delta_filter(self) -> None:
        result = RiskFilter(
            {
                "risk_threshold": 0.65,
                "max_action_delta": 0.2,
                "keep_base_candidate": True,
            }
        ).filter(
            [
                {"candidate_id": 0, "risk_prob": 0.9, "action_delta": 0.0},
                {"candidate_id": 1, "risk_prob": 0.1, "action_delta": 0.3},
            ]
        )

        self.assertEqual(result["candidate_ids"], [0])
        self.assertEqual(result["filtered_candidate_ids"], [1])
        self.assertEqual(result["risk_filtered_candidate_ids"], [0])
        self.assertEqual(result["action_delta_filtered_candidate_ids"], [1])
        self.assertFalse(result["fallback"])

    def test_reranker_uses_configured_formula(self) -> None:
        result = Reranker().rank(
            [
                {
                    "candidate_id": 0,
                    "success_prob": 0.7,
                    "risk_prob": 0.1,
                    "lang_consistency_prob": 0.2,
                },
                {
                    "candidate_id": 1,
                    "success_prob": 0.6,
                    "risk_prob": 0.0,
                    "lang_consistency_prob": 0.5,
                },
            ]
        )

        self.assertEqual(result["selected"]["candidate_id"], 1)
        self.assertAlmostEqual(result["selected"]["score"], 0.85)

    def test_reranker_applies_deviation_penalty(self) -> None:
        result = Reranker({"deviation_weight": 1.0}).rank(
            [
                {
                    "candidate_id": 0,
                    "success_prob": 0.7,
                    "risk_prob": 0.0,
                    "lang_consistency_prob": 0.0,
                    "action_delta": 0.0,
                },
                {
                    "candidate_id": 1,
                    "success_prob": 0.8,
                    "risk_prob": 0.0,
                    "lang_consistency_prob": 0.0,
                    "action_delta": 0.2,
                },
            ]
        )

        self.assertEqual(result["selected"]["candidate_id"], 0)

    def test_reranker_base_switch_margin_keeps_base_for_small_gain(self) -> None:
        result = Reranker({"base_switch_margin": 0.05}).rank(
            [
                {
                    "candidate_id": 0,
                    "success_prob": 1.0,
                    "risk_prob": 0.0,
                    "lang_consistency_prob": 0.0,
                },
                {
                    "candidate_id": 1,
                    "success_prob": 1.03,
                    "risk_prob": 0.0,
                    "lang_consistency_prob": 0.0,
                },
            ]
        )

        self.assertEqual(result["selected"]["candidate_id"], 0)
        self.assertTrue(result["base_switch_blocked"])
        self.assertEqual(result["unconstrained_selected_candidate"], 1)
        self.assertAlmostEqual(result["base_score"], 1.0)
        self.assertAlmostEqual(result["best_non_base_score"], 1.03)

    def test_critic_scorer_loads_tiny_checkpoint(self) -> None:
        torch = _require_torch()
        from safesteer.critics.features import TabularCriticFeatureExtractor
        from safesteer.critics.mlp_critic import MLPCritic

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            config_path = tmp / "config.yaml"
            checkpoint_path = tmp / "checkpoint.pt"
            train_config = {
                "features": {
                    "action_dim": 4,
                    "action_chunk_horizon": 1,
                    "instruction_hash_dim": 4,
                    "task_hash_dim": 2,
                    "max_step": 10,
                },
                "model": {"hidden_dims": [4], "dropout": 0.0},
            }
            dump_yaml(train_config, config_path)
            extractor = TabularCriticFeatureExtractor(train_config["features"])
            model = MLPCritic(input_dim=extractor.feature_dim, hidden_dims=[4], dropout=0.0)
            for parameter in model.parameters():
                torch.nn.init.constant_(parameter, 0.0)
            torch.save({"model_state_dict": model.state_dict()}, checkpoint_path)

            scorer = CriticScorer(
                {
                    "checkpoint_path": str(checkpoint_path),
                    "config_path": str(config_path),
                    "device": "cpu",
                }
            )
            scored = scorer.score_candidates(
                observation={
                    "robot_state": {
                        "eef_position": [0.0, 0.0, 0.35],
                        "eef_axis_angle": [0.0, 0.0, 0.0],
                        "gripper_qpos": [0.0, 0.0],
                    }
                },
                instruction="test",
                task_id="0",
                t=0,
                candidates=[
                    {
                        "candidate_id": 0,
                        "action": [0.1, 0.0, 0.0, 0.0],
                        "action_chunk": [[0.1, 0.0, 0.0, 0.0]],
                    }
                ],
            )

        self.assertAlmostEqual(scored[0]["success_prob"], 0.5)
        self.assertAlmostEqual(scored[0]["risk_prob"], 0.5)
        self.assertAlmostEqual(scored[0]["lang_consistency_prob"], 0.5)

    def test_safesteer_agent_selects_action_and_records_metadata(self) -> None:
        policy = _StubPolicy(base_action=[0.1, 0.0, 0.0, 0.0])
        agent = SafeSteerAgent(
            action_sampler=ActionSampler(
                {"num_candidates": 2, "action_dim": 4, "noise_std": 0.0, "seed": 3}
            ),
            critic_scorer=_StubScorer(),
            risk_filter=RiskFilter({"risk_threshold": 0.65}),
            reranker=Reranker(),
        )

        result = agent.select_action(
            policy=policy,
            observation={"robot_state": {"eef_position": [0.0, 0.0, 0.35]}},
            instruction="test",
            task_id="0",
            t=0,
        )

        self.assertEqual(result["selected_candidate"]["candidate_id"], 1)
        self.assertEqual(result["action"], [0.1, 0.0, 0.0, 0.0])
        self.assertFalse(result["metadata"]["fallback"])
        self.assertEqual(result["metadata"]["selected_candidate"], 1)
        self.assertEqual(len(result["metadata"]["candidates"]), 2)
        self.assertEqual(result["metadata"]["policy_metadata"]["queried_model"], True)
        self.assertIn("action_delta", result["metadata"]["candidates"][0])
        self.assertIn("base_score", result["metadata"])
        self.assertIn("best_non_base_score", result["metadata"])
        self.assertIn("base_switch_blocked", result["metadata"])
        self.assertIn("max_action_delta", result["metadata"])

    def test_base_mode_does_not_instantiate_critic_agent(self) -> None:
        config = {
            "critic": {
                "checkpoint_path": "/does/not/exist/checkpoint.pt",
                "config_path": "/does/not/exist/config.yaml",
            }
        }

        self.assertIsNone(_build_agent(config, "base"))

    def test_base_mode_decision_metadata_uses_policy_action(self) -> None:
        policy = _StubPolicy(base_action=[0.3, 0.0, -0.1, 0.2])

        result = _select_base_action(
            policy=policy,
            observation={"robot_state": {"eef_position": [0.0, 0.0, 0.35]}},
            instruction="test",
            policy_cfg={"horizon": 1, "temperature": 0.0},
        )

        self.assertEqual(result["action"], [0.3, 0.0, -0.1, 0.2])
        self.assertEqual(result["metadata"]["base_action"], [0.3, 0.0, -0.1, 0.2])
        self.assertEqual(result["metadata"]["selected_candidate"], 0)
        self.assertFalse(result["metadata"]["fallback"])
        self.assertEqual(result["metadata"]["filtered_candidate_count"], 0)
        self.assertEqual(result["metadata"]["policy_metadata"]["queried_model"], True)
        self.assertTrue(result["metadata"]["candidates"][0]["selected"])
        self.assertEqual(result["metadata"]["candidates"][0]["action_delta"], 0.0)
        self.assertEqual(result["metadata"]["base_switch_margin"], 0.0)
        self.assertFalse(result["metadata"]["base_switch_blocked"])


class _StubPolicy:
    def __init__(self, base_action: list[float]) -> None:
        self.base_action = base_action
        self.num_calls = 0

    def sample_actions(self, **_: object) -> dict[str, object]:
        self.num_calls += 1
        return {
            "actions": [[list(self.base_action)]],
            "metadata": {"queried_model": True},
        }


class _StubScorer:
    def score_candidates(self, **kwargs: object) -> list[dict[str, object]]:
        candidates = kwargs["candidates"]
        scored = []
        for candidate in candidates:  # type: ignore[union-attr]
            item = dict(candidate)
            if int(item["candidate_id"]) == 0:
                item.update(
                    {
                        "success_prob": 0.8,
                        "risk_prob": 0.9,
                        "lang_consistency_prob": 0.2,
                    }
                )
            else:
                item.update(
                    {
                        "success_prob": 0.7,
                        "risk_prob": 0.1,
                        "lang_consistency_prob": 0.9,
                    }
                )
            scored.append(item)
        return scored


def _require_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise unittest.SkipTest("torch is not installed") from exc
    return torch


if __name__ == "__main__":
    unittest.main()
