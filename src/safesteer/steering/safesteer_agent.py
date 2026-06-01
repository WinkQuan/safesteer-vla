from __future__ import annotations

import math
from typing import Any

from safesteer.steering.action_sampler import ActionSampler
from safesteer.steering.critic_scorer import CriticScorer
from safesteer.steering.reranker import Reranker
from safesteer.steering.risk_filter import RiskFilter


class SafeSteerAgent:
    """SafeSteer inference wrapper: sample, score, filter, rerank."""

    def __init__(
        self,
        action_sampler: ActionSampler,
        critic_scorer: Any,
        risk_filter: RiskFilter,
        reranker: Reranker,
    ) -> None:
        self.action_sampler = action_sampler
        self.critic_scorer = critic_scorer
        self.risk_filter = risk_filter
        self.reranker = reranker

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SafeSteerAgent":
        seed = int(config.get("run", {}).get("seed", 0))
        sampler_cfg = dict(config.get("sampler", {}))
        sampler_cfg.setdefault("seed", seed)
        return cls(
            action_sampler=ActionSampler(sampler_cfg),
            critic_scorer=CriticScorer(dict(config.get("critic", {}))),
            risk_filter=RiskFilter(dict(config.get("risk_filter", {}))),
            reranker=Reranker(dict(config.get("reranker", {}))),
        )

    def select_action(
        self,
        policy: Any,
        observation: dict[str, Any],
        instruction: str,
        task_id: str,
        t: int,
    ) -> dict[str, Any]:
        sample_result = self.action_sampler.sample(policy, observation, instruction)
        candidates = _annotate_action_delta(
            candidates=sample_result["candidates"],
            base_action=sample_result["base_action"],
        )
        scored_candidates = self.critic_scorer.score_candidates(
            observation=observation,
            instruction=instruction,
            task_id=task_id,
            t=t,
            candidates=candidates,
        )
        for candidate in scored_candidates:
            candidate["score"] = self.reranker.score(candidate)

        filter_result = self.risk_filter.filter(scored_candidates)
        rank_result = self.reranker.rank(
            scored_candidates,
            candidate_ids=filter_result["candidate_ids"],
        )
        selected = rank_result["selected"]
        selected_id = int(selected["candidate_id"])
        allowed_ids = set(int(candidate_id) for candidate_id in filter_result["candidate_ids"])
        fallback = bool(filter_result["fallback"])
        candidates = []
        for candidate in scored_candidates:
            item = dict(candidate)
            item["passed_risk_filter"] = int(item["candidate_id"]) in allowed_ids and not fallback
            item["eligible_for_selection"] = int(item["candidate_id"]) in allowed_ids
            item["selected"] = int(item["candidate_id"]) == selected_id
            candidates.append(item)

        policy_outputs = sample_result.get("policy_outputs", {})
        metadata = {
            "base_action": sample_result["base_action"],
            "selected_candidate": selected_id,
            "selected_action": selected["action"],
            "selected_score": float(selected["score"]),
            "candidates": candidates,
            "ranked_candidates": rank_result["ranked_candidates"],
            "risk_filter": filter_result,
            "fallback": fallback,
            "fallback_reason": filter_result["fallback_reason"],
            "filtered_candidate_count": len(filter_result["filtered_candidate_ids"]),
            "base_score": rank_result["base_score"],
            "best_non_base_score": rank_result["best_non_base_score"],
            "base_switch_margin": rank_result["base_switch_margin"],
            "base_switch_blocked": rank_result["base_switch_blocked"],
            "unconstrained_selected_candidate": rank_result[
                "unconstrained_selected_candidate"
            ],
            "deviation_weight": float(self.reranker.config.deviation_weight),
            "max_action_delta": filter_result["max_action_delta"],
            "policy_metadata": dict(policy_outputs.get("metadata", {})),
        }
        return {
            "action": list(selected["action"]),
            "selected_candidate": selected,
            "candidates": candidates,
            "metadata": metadata,
        }


def _annotate_action_delta(
    candidates: list[dict[str, Any]],
    base_action: list[float],
) -> list[dict[str, Any]]:
    annotated = []
    for candidate in candidates:
        item = dict(candidate)
        item["action_delta"] = _action_delta(item.get("action", []), base_action)
        annotated.append(item)
    return annotated


def _action_delta(action: Any, base_action: list[float]) -> float:
    if not isinstance(action, (list, tuple)):
        return 0.0
    width = min(len(action), len(base_action))
    total = 0.0
    for idx in range(width):
        diff = float(action[idx]) - float(base_action[idx])
        total += diff * diff
    return math.sqrt(total)
