from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RerankerConfig:
    success_weight: float = 1.0
    lang_consistency_weight: float = 0.5
    risk_weight: float = 1.0


class Reranker:
    """Select the highest scoring candidate after risk filtering."""

    def __init__(self, config: dict[str, Any] | RerankerConfig | None = None) -> None:
        self.config = _coerce_config(config)

    def rank(
        self,
        candidates: list[dict[str, Any]],
        candidate_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        allowed = set(candidate_ids) if candidate_ids is not None else None
        ranked = []
        for candidate in candidates:
            candidate_id = int(candidate["candidate_id"])
            if allowed is not None and candidate_id not in allowed:
                continue
            scored = dict(candidate)
            scored["score"] = self.score(candidate)
            ranked.append(scored)
        if not ranked:
            raise ValueError("No candidates available for reranking.")
        ranked.sort(key=lambda item: (-float(item["score"]), int(item["candidate_id"])))
        return {"selected": ranked[0], "ranked_candidates": ranked}

    def score(self, candidate: dict[str, Any]) -> float:
        return (
            float(self.config.success_weight) * float(candidate.get("success_prob", 0.0))
            + float(self.config.lang_consistency_weight)
            * float(candidate.get("lang_consistency_prob", 0.0))
            - float(self.config.risk_weight) * float(candidate.get("risk_prob", 0.0))
        )


def _coerce_config(config: dict[str, Any] | RerankerConfig | None) -> RerankerConfig:
    if config is None:
        return RerankerConfig()
    if isinstance(config, RerankerConfig):
        return config
    return RerankerConfig(
        success_weight=float(config.get("success_weight", 1.0)),
        lang_consistency_weight=float(config.get("lang_consistency_weight", 0.5)),
        risk_weight=float(config.get("risk_weight", 1.0)),
    )
