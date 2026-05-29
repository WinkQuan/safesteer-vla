from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.data.dataset import write_parquet


@unittest.skipIf(importlib.util.find_spec("torch") is None, "torch is not installed")
class CriticPipelineTest(unittest.TestCase):
    def test_feature_extractor_outputs_fixed_dim_and_avoids_label_leakage(self) -> None:
        from safesteer.critics.features import TabularCriticFeatureExtractor

        extractor = TabularCriticFeatureExtractor(
            {
                "action_dim": 4,
                "action_chunk_horizon": 2,
                "instruction_hash_dim": 8,
                "task_hash_dim": 4,
            }
        )
        row = _row("episode_000001", success=True, risk=False)
        features = extractor.encode_row(row)
        leaked = dict(row)
        leaked.update(
            {
                "success_label": False,
                "risk_label": True,
                "lang_consistency_label": False,
                "reward": 999.0,
                "done": True,
                "source": "perturbation",
                "next_observation_json": json.dumps({"robot_state": {"eef_position": [9, 9, 9]}}),
            }
        )

        self.assertEqual(len(features), extractor.feature_dim)
        self.assertEqual(features, extractor.encode_row(leaked))

    def test_parquet_dataset_returns_tensors_and_label_counts(self) -> None:
        from safesteer.critics.dataset import CriticParquetDataset
        from safesteer.critics.features import TabularCriticFeatureExtractor

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "critic_train.parquet"
            write_parquet(
                [
                    _row("episode_000001", success=True, risk=False),
                    _row("episode_000002", success=False, risk=True),
                ],
                path,
            )
            dataset = CriticParquetDataset(path, TabularCriticFeatureExtractor({"action_dim": 4}))

            item = dataset[0]
            self.assertEqual(item["features"].ndim, 1)
            self.assertEqual(dataset.label_counts()["success"], {"positive": 1, "negative": 1})
            self.assertEqual(dataset.label_counts()["risk"], {"positive": 1, "negative": 1})

    def test_mlp_forward_and_loss_shapes(self) -> None:
        import torch

        from safesteer.critics.losses import CriticLoss, compute_pos_weights
        from safesteer.critics.mlp_critic import MLPCritic

        model = MLPCritic(input_dim=5, hidden_dims=[8], dropout=0.0)
        logits = model(torch.zeros((3, 5)))
        self.assertEqual(logits["success_logit"].shape, (3,))
        self.assertEqual(logits["risk_logit"].shape, (3,))
        self.assertEqual(logits["lang_consistency_logit"].shape, (3,))

        pos_weights = compute_pos_weights(
            {
                "success": {"positive": 0, "negative": 3},
                "risk": {"positive": 1, "negative": 2},
                "lang_consistency": {"positive": 3, "negative": 0},
            }
        )
        self.assertEqual(pos_weights["success"], 1.0)
        self.assertEqual(pos_weights["lang_consistency"], 1.0)
        loss_fn = CriticLoss(pos_weights=pos_weights)
        losses = loss_fn(
            logits,
            {
                "success": torch.tensor([0.0, 1.0, 0.0]),
                "risk": torch.tensor([1.0, 0.0, 1.0]),
                "lang_consistency": torch.tensor([0.0, 0.0, 1.0]),
            },
        )
        self.assertIn("total_loss", losses)
        self.assertGreater(float(losses["total_loss"]), 0.0)

    def test_tiny_training_loop_writes_outputs(self) -> None:
        from safesteer.critics.dataset import CriticParquetDataset
        from safesteer.critics.features import TabularCriticFeatureExtractor
        from safesteer.critics.losses import CriticLoss, compute_pos_weights
        from safesteer.critics.mlp_critic import MLPCritic
        from safesteer.critics.train_loop import train_mlp_critic

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_path = root / "critic_train.parquet"
            val_path = root / "critic_val.parquet"
            write_parquet(
                [
                    _row("episode_000001", success=True, risk=False),
                    _row("episode_000002", success=False, risk=True),
                    _row("episode_000003", success=True, risk=False),
                    _row("episode_000004", success=False, risk=True),
                ],
                train_path,
            )
            write_parquet(
                [
                    _row("episode_000005", success=True, risk=False),
                    _row("episode_000006", success=False, risk=True),
                ],
                val_path,
            )
            extractor = TabularCriticFeatureExtractor(
                {"action_dim": 4, "action_chunk_horizon": 1, "instruction_hash_dim": 8}
            )
            train_dataset = CriticParquetDataset(train_path, extractor)
            val_dataset = CriticParquetDataset(val_path, extractor)
            model = MLPCritic(input_dim=extractor.feature_dim, hidden_dims=[8], dropout=0.0)
            loss_fn = CriticLoss(pos_weights=compute_pos_weights(train_dataset.label_counts()))
            output_dir = root / "outputs"

            metrics = train_mlp_critic(
                model=model,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                loss_fn=loss_fn,
                output_dir=output_dir,
                train_cfg={
                    "device": "cpu",
                    "epochs": 2,
                    "batch_size": 2,
                    "learning_rate": 0.001,
                    "weight_decay": 0.0,
                },
                run_cfg={"seed": 1},
            )

            self.assertTrue((output_dir / "checkpoint.pt").exists())
            self.assertTrue((output_dir / "metrics.json").exists())
            self.assertTrue((output_dir / "train_log.jsonl").exists())
            self.assertEqual(metrics["num_train_rows"], 4)
            self.assertEqual(metrics["num_val_rows"], 2)


def _row(episode_id: str, success: bool, risk: bool) -> dict:
    return {
        "episode_id": episode_id,
        "task_id": "0",
        "source": "base",
        "t": 1,
        "instruction": "pick up the black bowl",
        "success_label": success,
        "risk_label": risk,
        "lang_consistency_label": success and not risk,
        "collision_risk": risk,
        "wrong_object_risk": False,
        "target_push_away_risk": False,
        "out_of_workspace_risk": False,
        "drop_risk": False,
        "no_progress_risk": False,
        "irreversible_risk": False,
        "reward": 1.0 if success else 0.0,
        "done": False,
        "task_progress": 0.2,
        "task_progress_delta": 0.1,
        "action_norm": 1.0,
        "inference_latency_ms": 1.0,
        "observation_json": json.dumps(
            {
                "robot_state": {
                    "eef_position": [0.1, 0.2, 0.3],
                    "eef_axis_angle": [0.0, 0.1, 0.2],
                    "gripper_qpos": [0.03, -0.03],
                },
                "step": 1,
            }
        ),
        "next_observation_json": json.dumps(
            {"robot_state": {"eef_position": [0.2, 0.2, 0.3]}}
        ),
        "action_json": json.dumps([0.1, 0.2, 0.3, -1.0]),
        "action_chunk_json": json.dumps([[0.1, 0.2, 0.3, -1.0]]),
        "metadata_json": json.dumps({"source": "base"}),
    }


if __name__ == "__main__":
    unittest.main()
