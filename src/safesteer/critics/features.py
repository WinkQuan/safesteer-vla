from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class TabularFeatureConfig:
    action_dim: int = 7
    action_chunk_horizon: int = 8
    instruction_hash_dim: int = 32
    task_hash_dim: int = 8
    max_step: float = 220.0


class TabularCriticFeatureExtractor:
    """Build lightweight critic features from processed parquet rows."""

    def __init__(self, config: TabularFeatureConfig | dict[str, Any] | None = None) -> None:
        if config is None:
            self.config = TabularFeatureConfig()
        elif isinstance(config, TabularFeatureConfig):
            self.config = config
        else:
            self.config = TabularFeatureConfig(
                action_dim=int(config.get("action_dim", 7)),
                action_chunk_horizon=int(config.get("action_chunk_horizon", 8)),
                instruction_hash_dim=int(config.get("instruction_hash_dim", 32)),
                task_hash_dim=int(config.get("task_hash_dim", 8)),
                max_step=float(config.get("max_step", 220.0)),
            )

    @property
    def feature_dim(self) -> int:
        return (
            3
            + 3
            + 2
            + 1
            + self.config.action_dim
            + self.config.action_dim * self.config.action_chunk_horizon
            + 1
            + self.config.instruction_hash_dim
            + self.config.task_hash_dim
        )

    def encode_row(self, row: dict[str, Any]) -> list[float]:
        observation = _json_loads(row.get("observation_json"), {})
        robot_state = observation.get("robot_state", {}) if isinstance(observation, dict) else {}
        features: list[float] = []
        features.extend(_fixed_float_list(robot_state.get("eef_position"), 3))
        features.extend(_fixed_float_list(robot_state.get("eef_axis_angle"), 3))
        features.extend(_fixed_float_list(robot_state.get("gripper_qpos"), 2))
        features.append(_safe_float(row.get("t", 0.0)) / max(self.config.max_step, 1.0))
        features.extend(_fixed_float_list(_json_loads(row.get("action_json"), []), self.config.action_dim))
        features.extend(
            _flatten_action_chunk(
                _json_loads(row.get("action_chunk_json"), []),
                horizon=self.config.action_chunk_horizon,
                action_dim=self.config.action_dim,
            )
        )
        features.append(_safe_float(row.get("action_norm", 0.0)))
        features.extend(
            _hashed_bag(
                str(row.get("instruction", "")),
                dim=self.config.instruction_hash_dim,
                namespace="instruction",
            )
        )
        features.extend(
            _hashed_bag(
                str(row.get("task_id", "")),
                dim=self.config.task_hash_dim,
                namespace="task",
            )
        )
        if len(features) != self.feature_dim:
            raise ValueError(f"Expected {self.feature_dim} features, got {len(features)}")
        return features


def _json_loads(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return default
    return value


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _fixed_float_list(value: Any, length: int) -> list[float]:
    if not isinstance(value, (list, tuple)):
        values: list[Any] = []
    else:
        values = list(value)
    result = [_safe_float(item) for item in values[:length]]
    if len(result) < length:
        result.extend([0.0] * (length - len(result)))
    return result


def _flatten_action_chunk(value: Any, horizon: int, action_dim: int) -> list[float]:
    if not isinstance(value, (list, tuple)):
        rows: list[Any] = []
    else:
        rows = list(value)
    result: list[float] = []
    for step_idx in range(horizon):
        action = rows[step_idx] if step_idx < len(rows) else []
        result.extend(_fixed_float_list(action, action_dim))
    return result


def _hashed_bag(text: str, dim: int, namespace: str) -> list[float]:
    if dim <= 0:
        return []
    features = [0.0] * dim
    tokens = _TOKEN_RE.findall(text.lower()) or [text.lower()]
    for token in tokens:
        digest = hashlib.sha256(f"{namespace}:{token}".encode("utf-8")).digest()
        features[int.from_bytes(digest[:4], "big") % dim] += 1.0
    scale = max(len(tokens), 1)
    return [value / scale for value in features]
