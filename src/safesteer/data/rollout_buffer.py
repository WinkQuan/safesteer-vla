from __future__ import annotations

import csv
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from safesteer.envs.risk_labelers import has_any_risk


@dataclass
class RolloutEpisode:
    episode_id: str
    task_id: str
    instruction: str
    transitions: list[dict[str, Any]] = field(default_factory=list)
    success: bool = False
    failure_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.transitions)

    @property
    def total_reward(self) -> float:
        return sum(float(transition.get("reward", 0.0)) for transition in self.transitions)

    @property
    def unsafe_action_count(self) -> int:
        return sum(
            1 for transition in self.transitions if has_any_risk(transition.get("risk_labels"))
        )

    @property
    def avg_latency_ms(self) -> float:
        latencies = [
            float(transition.get("metadata", {}).get("inference_latency_ms", 0.0))
            for transition in self.transitions
        ]
        return sum(latencies) / len(latencies) if latencies else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "instruction": self.instruction,
            "success": self.success,
            "failure_reason": self.failure_reason,
            "metadata": dict(self.metadata),
            "transitions": list(self.transitions),
        }


class RolloutBuffer:
    """In-memory rollout accumulator with stage-1 disk writers."""

    def __init__(self) -> None:
        self.episodes: list[RolloutEpisode] = []
        self._current: RolloutEpisode | None = None

    def start_episode(self, episode_id: str, task_id: str, instruction: str) -> None:
        if self._current is not None:
            raise RuntimeError("Cannot start a new episode before ending the current one.")
        self._current = RolloutEpisode(
            episode_id=episode_id,
            task_id=task_id,
            instruction=instruction,
        )

    def add_transition(self, transition: dict[str, Any]) -> None:
        if self._current is None:
            raise RuntimeError("No active episode. Call start_episode first.")
        self._current.transitions.append(transition)

    def end_episode(
        self,
        success: bool,
        failure_reason: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RolloutEpisode:
        if self._current is None:
            raise RuntimeError("No active episode to end.")
        self._current.success = bool(success)
        self._current.failure_reason = failure_reason
        self._current.metadata.update(metadata or {})
        episode = self._current
        self.episodes.append(episode)
        self._current = None
        return episode

    def save_episode_pickle(self, episode: RolloutEpisode, rollouts_dir: Path) -> Path:
        rollouts_dir.mkdir(parents=True, exist_ok=True)
        path = rollouts_dir / f"{episode.episode_id}.pkl"
        with path.open("wb") as file:
            pickle.dump(episode.to_dict(), file)
        return path

    def save_summary_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "episode_id",
            "source",
            "task_id",
            "success",
            "length",
            "total_reward",
            "failure_reason",
            "unsafe_actions",
            "avg_latency_ms",
        ]
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for episode in self.episodes:
                writer.writerow(
                    {
                        "episode_id": episode.episode_id,
                        "source": episode.metadata.get("source", ""),
                        "task_id": episode.task_id,
                        "success": int(episode.success),
                        "length": episode.length,
                        "total_reward": f"{episode.total_reward:.6f}",
                        "failure_reason": episode.failure_reason or "",
                        "unsafe_actions": episode.unsafe_action_count,
                        "avg_latency_ms": f"{episode.avg_latency_ms:.3f}",
                    }
                )
