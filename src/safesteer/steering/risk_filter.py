from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RiskFilterConfig:
    risk_threshold: float = 0.65
    max_action_delta: float | None = None
    keep_base_candidate: bool = False


class RiskFilter:
    """Filter candidate actions by predicted risk probability."""

    def __init__(self, config: dict[str, Any] | RiskFilterConfig | None = None) -> None:
        self.config = _coerce_config(config)

    def filter(self, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        if not candidates:
            raise ValueError("Cannot filter an empty candidate set.")

        threshold = float(self.config.risk_threshold)
        max_action_delta = self.config.max_action_delta
        keep_base_candidate = bool(self.config.keep_base_candidate)
        delta_filtered_ids = [
            int(candidate["candidate_id"])
            for candidate in candidates
            if not _passes_action_delta(candidate, max_action_delta)
        ]
        risk_filtered_ids = [
            int(candidate["candidate_id"])
            for candidate in candidates
            if float(candidate.get("risk_prob", 1.0)) >= threshold
        ]
        safe = [
            candidate
            for candidate in candidates
            if _is_kept_base_candidate(candidate, keep_base_candidate)
            or (
                float(candidate.get("risk_prob", 1.0)) < threshold
                and _passes_action_delta(candidate, max_action_delta)
            )
        ]
        if safe:
            safe_ids = {int(item["candidate_id"]) for item in safe}
            return {
                "candidate_ids": [int(candidate["candidate_id"]) for candidate in safe],
                "filtered_candidate_ids": [
                    int(candidate["candidate_id"])
                    for candidate in candidates
                    if int(candidate["candidate_id"]) not in safe_ids
                ],
                "fallback": False,
                "fallback_reason": None,
                "risk_threshold": threshold,
                "max_action_delta": max_action_delta,
                "keep_base_candidate": keep_base_candidate,
                "risk_filtered_candidate_ids": risk_filtered_ids,
                "action_delta_filtered_candidate_ids": delta_filtered_ids,
            }

        fallback_pool = [
            candidate
            for candidate in candidates
            if _passes_action_delta(candidate, max_action_delta)
        ] or list(candidates)
        fallback = min(
            fallback_pool,
            key=lambda candidate: (
                float(candidate.get("risk_prob", 1.0)),
                int(candidate["candidate_id"]),
            ),
        )
        fallback_reason = "all_candidates_above_risk_threshold"
        if max_action_delta is not None and delta_filtered_ids:
            fallback_reason = "all_candidates_failed_risk_or_action_delta_filter"
        return {
            "candidate_ids": [int(fallback["candidate_id"])],
            "filtered_candidate_ids": [int(candidate["candidate_id"]) for candidate in candidates],
            "fallback": True,
            "fallback_reason": fallback_reason,
            "risk_threshold": threshold,
            "max_action_delta": max_action_delta,
            "keep_base_candidate": keep_base_candidate,
            "risk_filtered_candidate_ids": risk_filtered_ids,
            "action_delta_filtered_candidate_ids": delta_filtered_ids,
        }


def _coerce_config(config: dict[str, Any] | RiskFilterConfig | None) -> RiskFilterConfig:
    if config is None:
        return RiskFilterConfig()
    if isinstance(config, RiskFilterConfig):
        return config
    raw_max_action_delta = config.get("max_action_delta")
    max_action_delta = (
        None if raw_max_action_delta is None else float(raw_max_action_delta)
    )
    return RiskFilterConfig(
        risk_threshold=float(config.get("risk_threshold", 0.65)),
        max_action_delta=max_action_delta,
        keep_base_candidate=bool(config.get("keep_base_candidate", False)),
    )


def _passes_action_delta(candidate: dict[str, Any], max_action_delta: float | None) -> bool:
    if max_action_delta is None:
        return True
    if int(candidate["candidate_id"]) == 0:
        return True
    return float(candidate.get("action_delta", 0.0)) <= float(max_action_delta)


def _is_kept_base_candidate(candidate: dict[str, Any], keep_base_candidate: bool) -> bool:
    return keep_base_candidate and int(candidate["candidate_id"]) == 0
