from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


HEADS = ("success", "risk", "lang_consistency")
LOGIT_KEYS = {
    "success": "success_logit",
    "risk": "risk_logit",
    "lang_consistency": "lang_consistency_logit",
}


def compute_pos_weights(
    label_counts: dict[str, dict[str, int]],
    max_weight: float = 20.0,
) -> dict[str, float]:
    weights = {}
    for head in HEADS:
        counts = label_counts.get(head, {})
        positive = int(counts.get("positive", 0))
        negative = int(counts.get("negative", 0))
        if positive <= 0 or negative <= 0:
            weights[head] = 1.0
        else:
            weights[head] = min(float(negative) / float(positive), float(max_weight))
    return weights


class CriticLoss(nn.Module):
    def __init__(
        self,
        loss_weights: dict[str, float] | None = None,
        pos_weights: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.loss_weights = {head: 1.0 for head in HEADS}
        self.loss_weights.update(loss_weights or {})
        pos = {head: 1.0 for head in HEADS}
        pos.update(pos_weights or {})
        self.losses = nn.ModuleDict(
            {
                head: nn.BCEWithLogitsLoss(
                    pos_weight=torch.tensor(float(pos[head]), dtype=torch.float32)
                )
                for head in HEADS
            }
        )

    def forward(self, logits: dict[str, Any], labels: dict[str, Any]) -> dict[str, Any]:
        total = None
        outputs: dict[str, Any] = {}
        for head in HEADS:
            loss = self.losses[head](logits[LOGIT_KEYS[head]], labels[head])
            weighted = loss * float(self.loss_weights[head])
            outputs[f"{head}_loss"] = loss
            total = weighted if total is None else total + weighted
        outputs["total_loss"] = total
        return outputs
