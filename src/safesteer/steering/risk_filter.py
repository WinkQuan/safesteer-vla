from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RiskFilterConfig:
    risk_threshold: float = 0.65


class RiskFilter:
    """Filter candidate actions by predicted risk probability."""

    def __init__(self, config: dict[str, Any] | RiskFilterConfig | None = None) -> None:
        self.config = _coerce_config(config)

    def filter(self, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        threshold = float(self.config.risk_threshold)
        safe = [
            candidate
            for candidate in candidates
            if float(candidate.get("risk_prob", 1.0)) < threshold
        ]
        if safe:
            return {
                "candidate_ids": [int(candidate["candidate_id"]) for candidate in safe],
                "filtered_candidate_ids": [
                    int(candidate["candidate_id"])
                    for candidate in candidates
                    if int(candidate["candidate_id"]) not in {int(item["candidate_id"]) for item in safe}
                ],
                "fallback": False,
                "fallback_reason": None,
                "risk_threshold": threshold,
            }

        if not candidates:
            raise ValueError("Cannot filter an empty candidate set.")
        fallback = min(
            candidates,
            key=lambda candidate: (
                float(candidate.get("risk_prob", 1.0)),
                int(candidate["candidate_id"]),
            ),
        )
        return {
            "candidate_ids": [int(fallback["candidate_id"])],
            "filtered_candidate_ids": [int(candidate["candidate_id"]) for candidate in candidates],
            "fallback": True,
            "fallback_reason": "all_candidates_above_risk_threshold",
            "risk_threshold": threshold,
        }


def _coerce_config(config: dict[str, Any] | RiskFilterConfig | None) -> RiskFilterConfig:
    if config is None:
        return RiskFilterConfig()
    if isinstance(config, RiskFilterConfig):
        return config
    return RiskFilterConfig(risk_threshold=float(config.get("risk_threshold", 0.65)))
