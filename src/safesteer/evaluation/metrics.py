from __future__ import annotations

from collections import Counter
from typing import Any

from safesteer.data.rollout_buffer import RolloutEpisode
from safesteer.envs.risk_labelers import normalize_risk_labels


def compute_stage1_metrics(episodes: list[RolloutEpisode]) -> dict[str, Any]:
    num_episodes = len(episodes)
    num_success = sum(1 for episode in episodes if episode.success)
    num_failures = num_episodes - num_success
    total_steps = sum(episode.length for episode in episodes)
    failure_reasons = Counter(
        episode.failure_reason or "unknown" for episode in episodes if not episode.success
    )

    risk_counts: Counter[str] = Counter()
    unsafe_steps = 0
    latencies = []
    vla_query_count = 0
    has_explicit_vla_query_count = False
    for episode in episodes:
        for transition in episode.transitions:
            labels = normalize_risk_labels(transition.get("risk_labels"))
            if any(labels.values()):
                unsafe_steps += 1
            risk_counts.update(key for key, value in labels.items() if value)
            metadata = transition.get("metadata", {})
            latency = metadata.get("inference_latency_ms")
            if latency is not None:
                latencies.append(float(latency))
            policy_metadata = metadata.get("policy_metadata", {})
            if "queried_model" in policy_metadata:
                has_explicit_vla_query_count = True
                vla_query_count += int(bool(policy_metadata["queried_model"]))

    avg_episode_length = total_steps / num_episodes if num_episodes else 0.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    safe_denominator = max(total_steps, 1)

    return {
        "num_episodes": num_episodes,
        "success_rate": num_success / num_episodes if num_episodes else 0.0,
        "avg_episode_length": avg_episode_length,
        "avg_inference_latency_ms": avg_latency,
        "num_failures": num_failures,
        "failure_reasons": dict(sorted(failure_reasons.items())),
        "unsafe_action_rate": unsafe_steps / safe_denominator,
        "collision_rate": risk_counts["collision_risk"] / safe_denominator,
        "wrong_target_rate": risk_counts["wrong_object_risk"] / safe_denominator,
        "irreversible_failure_rate": risk_counts["irreversible_risk"] / safe_denominator,
        "recovery_trigger_rate": 0.0,
        "recovery_success_rate": 0.0,
        "avg_recovery_steps": 0.0,
        "avg_vla_query_count": (
            vla_query_count / num_episodes
            if has_explicit_vla_query_count and num_episodes
            else avg_episode_length
        ),
    }
