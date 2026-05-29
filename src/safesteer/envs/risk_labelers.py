from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


RISK_KEYS = (
    "collision_risk",
    "wrong_object_risk",
    "target_push_away_risk",
    "out_of_workspace_risk",
    "drop_risk",
    "no_progress_risk",
    "irreversible_risk",
)


def normalize_risk_labels(raw_labels: dict[str, Any] | None) -> dict[str, bool]:
    """Return a complete boolean risk-label dictionary."""

    raw_labels = raw_labels or {}
    return {key: bool(raw_labels.get(key, False)) for key in RISK_KEYS}


def has_any_risk(raw_labels: dict[str, Any] | None) -> bool:
    return any(normalize_risk_labels(raw_labels).values())


@dataclass
class HeuristicRiskLabeler:
    """Merge simulator risk info with simple transition-level heuristics."""

    workspace_low: tuple[float, float, float] = (-1.0, -1.0, 0.0)
    workspace_high: tuple[float, float, float] = (1.0, 1.0, 1.2)
    collision_action_norm_threshold: float = 1.5
    no_progress_epsilon: float = 1e-6

    def label_transition(
        self,
        observation: dict[str, Any],
        next_observation: dict[str, Any],
        action: Any,
        env_info: dict[str, Any] | None,
        previous_progress: float,
        task_progress: float,
    ) -> dict[str, bool]:
        """Return complete risk labels plus aggregate ``risk_label``."""

        env_info = env_info or {}
        labels = normalize_risk_labels(env_info.get("risk_labels"))
        action_norm = compute_action_norm(action)
        progress_delta = float(task_progress) - float(previous_progress)
        progress_available = bool(env_info.get("task_progress_available", True))

        if action_norm > self.collision_action_norm_threshold:
            labels["collision_risk"] = True
        if progress_available:
            if progress_delta < -self.no_progress_epsilon:
                labels["target_push_away_risk"] = True
            if progress_delta <= self.no_progress_epsilon:
                labels["no_progress_risk"] = True

        position = _extract_eef_position(next_observation) or _extract_eef_position(observation)
        if position is not None and self._is_out_of_workspace(position):
            labels["out_of_workspace_risk"] = True
            labels["irreversible_risk"] = True
        elif labels["out_of_workspace_risk"]:
            labels["irreversible_risk"] = True

        labels["risk_label"] = any(labels[key] for key in RISK_KEYS)
        return labels

    def _is_out_of_workspace(self, position: list[float]) -> bool:
        if len(position) < 3:
            return False
        return any(
            position[idx] < self.workspace_low[idx] or position[idx] > self.workspace_high[idx]
            for idx in range(3)
        )


def compute_action_norm(action: Any) -> float:
    values = _flatten_numeric(action)
    return math.sqrt(sum(value * value for value in values))


def _extract_eef_position(observation: dict[str, Any]) -> list[float] | None:
    robot_state = observation.get("robot_state", {})
    position = robot_state.get("eef_position")
    if position is None:
        return None
    return [float(value) for value in list(position)]


def _flatten_numeric(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        values: list[float] = []
        for item in value.values():
            values.extend(_flatten_numeric(item))
        return values
    if isinstance(value, (str, bytes)):
        return []
    try:
        iterator = iter(value)
    except TypeError:
        return []
    values = []
    for item in iterator:
        values.extend(_flatten_numeric(item))
    return values
