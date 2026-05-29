#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.critics.dataset import CriticParquetDataset
from safesteer.critics.features import TabularCriticFeatureExtractor
from safesteer.critics.losses import CriticLoss, compute_pos_weights
from safesteer.critics.mlp_critic import MLPCritic
from safesteer.critics.train_loop import train_mlp_critic
from safesteer.utils.config import apply_overrides, dump_yaml, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a supervised SafeSteer critic.")
    parser.add_argument(
        "--config",
        default="configs/experiment/stage3_train_critic.yaml",
        help="Path to a stage-3 critic training config.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override config values with dotted key=value.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args.override)
    run_cfg = dict(config.get("run", {}))
    data_cfg = dict(config.get("data", {}))
    feature_cfg = dict(config.get("features", {}))
    model_cfg = dict(config.get("model", {}))
    train_cfg = dict(config.get("train", {}))

    output_dir = Path(run_cfg.get("output_dir", "outputs/critics/stage3_mlp"))
    output_dir.mkdir(parents=True, exist_ok=True)
    dump_yaml(config, output_dir / "config.yaml")

    extractor = TabularCriticFeatureExtractor(feature_cfg)
    train_dataset = CriticParquetDataset(data_cfg["train_path"], extractor)
    val_dataset = CriticParquetDataset(data_cfg["val_path"], extractor)
    pos_weights = compute_pos_weights(
        train_dataset.label_counts(),
        max_weight=float(train_cfg.get("pos_weight_max", 20.0)),
    )
    model = MLPCritic(
        input_dim=extractor.feature_dim,
        hidden_dims=list(model_cfg.get("hidden_dims", [256, 256])),
        dropout=float(model_cfg.get("dropout", 0.1)),
    )
    loss_fn = CriticLoss(
        loss_weights=dict(train_cfg.get("loss_weights", {})),
        pos_weights=pos_weights,
    )
    metrics = train_mlp_critic(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        loss_fn=loss_fn,
        output_dir=output_dir,
        train_cfg=train_cfg,
        run_cfg=run_cfg,
    )
    metrics["pos_weights"] = pos_weights
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
