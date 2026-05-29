from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from safesteer.critics.losses import HEADS, LOGIT_KEYS


def train_mlp_critic(
    model: Any,
    train_dataset: Any,
    val_dataset: Any,
    loss_fn: Any,
    output_dir: str | Path,
    train_cfg: dict[str, Any],
    run_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    seed = int((run_cfg or {}).get("seed", train_cfg.get("seed", 0)))
    _set_seed(seed)
    device = _resolve_device(str(train_cfg.get("device", "auto")))
    model.to(device)
    loss_fn.to(device)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    log_path = output_path / "train_log.jsonl"
    checkpoint_path = output_path / "checkpoint.pt"

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(train_cfg.get("batch_size", 128)),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(train_cfg.get("batch_size", 128)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )

    best_val_loss = float("inf")
    best_epoch = 0
    history = []
    epochs = int(train_cfg.get("epochs", 30))
    with log_path.open("w", encoding="utf-8") as log_file:
        for epoch in range(1, epochs + 1):
            train_metrics = _run_epoch(
                model=model,
                loader=train_loader,
                loss_fn=loss_fn,
                device=device,
                optimizer=optimizer,
            )
            val_metrics = _run_epoch(
                model=model,
                loader=val_loader,
                loss_fn=loss_fn,
                device=device,
                optimizer=None,
            )
            record = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }
            history.append(record)
            log_file.write(json.dumps(record, sort_keys=True) + "\n")
            log_file.flush()
            if val_metrics["total_loss"] < best_val_loss:
                best_val_loss = float(val_metrics["total_loss"])
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "train_cfg": dict(train_cfg),
                        "run_cfg": dict(run_cfg or {}),
                        "val_metrics": val_metrics,
                    },
                    checkpoint_path,
                )

    metrics = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "last_epoch": history[-1] if history else None,
        "checkpoint_path": str(checkpoint_path),
        "train_log_path": str(log_path),
        "num_train_rows": len(train_dataset),
        "num_val_rows": len(val_dataset),
        "device": str(device),
    }
    (output_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metrics


def _run_epoch(
    model: Any,
    loader: Any,
    loss_fn: Any,
    device: Any,
    optimizer: Any | None,
) -> dict[str, float]:
    import torch

    training = optimizer is not None
    model.train(training)
    totals = {"total_loss": 0.0}
    totals.update({f"{head}_loss": 0.0 for head in HEADS})
    correct = {head: 0.0 for head in HEADS}
    count = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            features = batch["features"].to(device)
            labels = {head: batch["labels"][head].to(device) for head in HEADS}
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            losses = loss_fn(logits, labels)
            if optimizer is not None:
                losses["total_loss"].backward()
                optimizer.step()
            batch_size = int(features.shape[0])
            count += batch_size
            for key in totals:
                totals[key] += float(losses[key].detach().cpu()) * batch_size
            for head in HEADS:
                predictions = (torch.sigmoid(logits[LOGIT_KEYS[head]]) >= 0.5).float()
                correct[head] += float((predictions == labels[head]).float().sum().detach().cpu())
    denominator = max(count, 1)
    metrics = {key: value / denominator for key, value in totals.items()}
    metrics.update({f"{head}_accuracy": correct[head] / denominator for head in HEADS})
    return metrics


def _resolve_device(device: str) -> Any:
    import torch

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
