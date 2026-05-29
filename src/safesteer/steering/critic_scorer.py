from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safesteer.critics.features import TabularCriticFeatureExtractor
from safesteer.critics.mlp_critic import MLPCritic
from safesteer.data.dataset import to_json_safe
from safesteer.envs.risk_labelers import compute_action_norm
from safesteer.utils.config import load_config


@dataclass
class CriticScorerConfig:
    checkpoint_path: str = "outputs/critics/stage3_mlp_real_mixed/checkpoint.pt"
    config_path: str | None = None
    device: str = "auto"


class CriticScorer:
    """Score candidate actions with a trained supervised MLP critic."""

    def __init__(self, config: dict[str, Any] | CriticScorerConfig | None = None) -> None:
        self.config = _coerce_config(config)
        self.checkpoint_path = Path(self.config.checkpoint_path)
        self.train_config_path = Path(
            self.config.config_path or self.checkpoint_path.parent / "config.yaml"
        )
        if not self.checkpoint_path.exists():
            raise RuntimeError(f"Critic checkpoint does not exist: {self.checkpoint_path}")
        if not self.train_config_path.exists():
            raise RuntimeError(f"Critic config does not exist: {self.train_config_path}")

        self.train_config = load_config(self.train_config_path)
        self.feature_extractor = TabularCriticFeatureExtractor(
            dict(self.train_config.get("features", {}))
        )
        model_cfg = dict(self.train_config.get("model", {}))
        self.model = MLPCritic(
            input_dim=self.feature_extractor.feature_dim,
            hidden_dims=list(model_cfg.get("hidden_dims", [256, 256])),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
        self._torch = _load_torch()
        self.device = _resolve_device(self._torch, self.config.device)
        checkpoint = self._torch.load(self.checkpoint_path, map_location=self.device)
        state_dict = checkpoint.get("model_state_dict") if isinstance(checkpoint, dict) else None
        if state_dict is None:
            raise RuntimeError(f"Critic checkpoint missing model_state_dict: {self.checkpoint_path}")
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def score_candidates(
        self,
        observation: dict[str, Any],
        instruction: str,
        task_id: str,
        t: int,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        rows = [
            _candidate_to_row(
                observation=observation,
                instruction=instruction,
                task_id=task_id,
                t=t,
                candidate=candidate,
            )
            for candidate in candidates
        ]
        features = [self.feature_extractor.encode_row(row) for row in rows]
        tensor = self._torch.tensor(features, dtype=self._torch.float32, device=self.device)
        with self._torch.no_grad():
            logits = self.model(tensor)
            success = self._torch.sigmoid(logits["success_logit"]).detach().cpu().tolist()
            risk = self._torch.sigmoid(logits["risk_logit"]).detach().cpu().tolist()
            lang = (
                self._torch.sigmoid(logits["lang_consistency_logit"]).detach().cpu().tolist()
            )

        scored = []
        for idx, candidate in enumerate(candidates):
            item = dict(candidate)
            item["success_prob"] = float(success[idx])
            item["risk_prob"] = float(risk[idx])
            item["lang_consistency_prob"] = float(lang[idx])
            scored.append(item)
        return scored


def _coerce_config(
    config: dict[str, Any] | CriticScorerConfig | None,
) -> CriticScorerConfig:
    if config is None:
        return CriticScorerConfig()
    if isinstance(config, CriticScorerConfig):
        return config
    return CriticScorerConfig(
        checkpoint_path=str(
            config.get("checkpoint_path", "outputs/critics/stage3_mlp_real_mixed/checkpoint.pt")
        ),
        config_path=config.get("config_path"),
        device=str(config.get("device", "auto")),
    )


def _candidate_to_row(
    observation: dict[str, Any],
    instruction: str,
    task_id: str,
    t: int,
    candidate: dict[str, Any],
) -> dict[str, Any]:
    action = candidate.get("action", [])
    action_chunk = candidate.get("action_chunk") or [action]
    return {
        "episode_id": "candidate",
        "task_id": str(task_id),
        "source": "safesteer_candidate",
        "t": int(t),
        "instruction": str(instruction),
        "action_norm": compute_action_norm(action),
        "observation_json": _json_dumps(to_json_safe(observation)),
        "action_json": _json_dumps(action),
        "action_chunk_json": _json_dumps(action_chunk),
    }


def _json_dumps(value: Any) -> str:
    return json.dumps(to_json_safe(value), sort_keys=True, separators=(",", ":"))


def _load_torch() -> Any:
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError("torch is required to run SafeSteer critic scoring.") from exc
    return torch


def _resolve_device(torch: Any, value: str) -> Any:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)
