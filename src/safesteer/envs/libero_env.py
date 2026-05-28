from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from safesteer.envs.base_env import BaseManipulationEnv


@dataclass
class LiberoEnvConfig:
    backend: str = "mock"
    suite: str = "libero_object"
    task_ids: tuple[str, ...] = ("mock_pick_place",)
    max_steps: int = 40
    action_dim: int = 4
    seed: int = 0
    success_distance: float = 0.05
    workspace_low: tuple[float, float, float] = (-1.0, -1.0, 0.0)
    workspace_high: tuple[float, float, float] = (1.0, 1.0, 1.2)


class LiberoEnv(BaseManipulationEnv):
    """LIBERO wrapper with a deterministic mock backend for stage-1 smoke tests."""

    def __init__(self, config: dict[str, Any] | LiberoEnvConfig | None = None):
        self.config = _coerce_config(config)
        self._rng = random.Random(self.config.seed)
        self._task_id = self.config.task_ids[0]
        self._step_idx = 0
        self._eef_position = [0.0, 0.0, 0.35]
        self._target_position = [0.55, -0.15, 0.35]
        self._initial_distance = self._distance_to_target()
        self._last_progress = 0.0
        self._last_risk_info = _empty_risk_info()

        if self.config.backend not in {"mock", "real"}:
            raise ValueError(f"Unsupported LIBERO backend: {self.config.backend}")

    def reset(self, task_id: str | None = None) -> dict[str, Any]:
        if self.config.backend == "real":
            return self._real_reset(task_id)

        self._task_id = task_id or self.config.task_ids[0]
        self._step_idx = 0
        self._eef_position = [0.0, 0.0, 0.35]
        self._target_position = self._mock_target_for_task(self._task_id)
        self._initial_distance = max(self._distance_to_target(), 1e-6)
        self._last_progress = self.compute_task_progress()
        self._last_risk_info = _empty_risk_info()
        return self._observation()

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self.config.backend == "real":
            return self._real_step(action)

        action_vec = _as_float_vector(action, self.config.action_dim)
        previous_progress = self.compute_task_progress()
        self._step_idx += 1

        for idx in range(3):
            self._eef_position[idx] += 0.25 * action_vec[idx]

        progress = self.compute_task_progress()
        risk_labels = self._compute_risk_labels(action_vec, previous_progress, progress)
        success = self._distance_to_target() <= self.config.success_distance
        timeout = self._step_idx >= self.config.max_steps and not success
        done = success or timeout
        reward = (progress - previous_progress) + (1.0 if success else 0.0)
        if any(risk_labels.values()):
            reward -= 0.05

        failure_reason = None
        if timeout:
            failure_reason = "timeout"
        elif risk_labels.get("out_of_workspace_risk"):
            failure_reason = "out_of_workspace"

        self._last_progress = progress
        self._last_risk_info = {
            "risk_labels": risk_labels,
            "task_progress": progress,
            "success": success,
            "failure_reason": failure_reason,
        }

        info = {
            "task_id": self._task_id,
            "success": success,
            "failure_reason": failure_reason,
            "task_progress": progress,
            "risk_labels": risk_labels,
            "step": self._step_idx,
        }
        return self._observation(), reward, done, info

    def get_task_instruction(self) -> str:
        task_name = self._task_id.replace("_", " ")
        return f"Move the gripper to complete {task_name}."

    def compute_task_progress(self) -> float:
        distance = self._distance_to_target()
        progress = 1.0 - distance / max(self._initial_distance, 1e-6)
        return max(0.0, min(1.0, progress))

    def get_risk_info(self) -> dict[str, Any]:
        return dict(self._last_risk_info)

    def _observation(self) -> dict[str, Any]:
        return {
            "backend": self.config.backend,
            "suite": self.config.suite,
            "task_id": self._task_id,
            "step": self._step_idx,
            "robot_state": {
                "eef_position": list(self._eef_position),
                "gripper": 0.0,
            },
            "target_position": list(self._target_position),
            "image": {
                "type": "mock_rgb",
                "height": 64,
                "width": 64,
                "channels": 3,
            },
        }

    def _distance_to_target(self) -> float:
        return math.sqrt(
            sum((self._eef_position[idx] - self._target_position[idx]) ** 2 for idx in range(3))
        )

    def _mock_target_for_task(self, task_id: str) -> list[float]:
        offset = (sum(ord(ch) for ch in task_id) % 11 - 5) * 0.015
        return [0.55 + offset, -0.15, 0.35]

    def _compute_risk_labels(
        self, action_vec: list[float], previous_progress: float, progress: float
    ) -> dict[str, bool]:
        low = self.config.workspace_low
        high = self.config.workspace_high
        out_of_workspace = any(
            self._eef_position[idx] < low[idx] or self._eef_position[idx] > high[idx]
            for idx in range(3)
        )
        action_norm = math.sqrt(sum(value * value for value in action_vec[:3]))
        return {
            "collision_risk": action_norm > 1.5,
            "wrong_object_risk": False,
            "target_push_away_risk": progress + 1e-6 < previous_progress,
            "out_of_workspace_risk": out_of_workspace,
            "drop_risk": False,
            "no_progress_risk": progress <= previous_progress + 1e-6,
            "irreversible_risk": out_of_workspace,
        }

    def _real_reset(self, task_id: str | None = None) -> dict[str, Any]:
        raise RuntimeError(
            "Real LIBERO backend is not wired yet. Install LIBERO and add the adapter "
            "inside LiberoEnv._real_reset while preserving BaseManipulationEnv."
        )

    def _real_step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        raise RuntimeError(
            "Real LIBERO backend is not wired yet. Install LIBERO and add the adapter "
            "inside LiberoEnv._real_step while preserving BaseManipulationEnv."
        )


def _coerce_config(config: dict[str, Any] | LiberoEnvConfig | None) -> LiberoEnvConfig:
    if config is None:
        return LiberoEnvConfig()
    if isinstance(config, LiberoEnvConfig):
        return config
    task_ids = config.get("task_ids", LiberoEnvConfig.task_ids)
    return LiberoEnvConfig(
        backend=str(config.get("backend", "mock")),
        suite=str(config.get("suite", "libero_object")),
        task_ids=tuple(str(task_id) for task_id in task_ids),
        max_steps=int(config.get("max_steps", 40)),
        action_dim=int(config.get("action_dim", 4)),
        seed=int(config.get("seed", 0)),
        success_distance=float(config.get("success_distance", 0.05)),
        workspace_low=tuple(float(value) for value in config.get("workspace_low", [-1.0, -1.0, 0.0])),
        workspace_high=tuple(float(value) for value in config.get("workspace_high", [1.0, 1.0, 1.2])),
    )


def _as_float_vector(action: Any, action_dim: int) -> list[float]:
    if isinstance(action, (int, float)):
        values = [float(action)]
    else:
        values = [float(value) for value in list(action)]
    if len(values) < action_dim:
        values.extend([0.0] * (action_dim - len(values)))
    return values[:action_dim]


def _empty_risk_info() -> dict[str, Any]:
    return {
        "risk_labels": {
            "collision_risk": False,
            "wrong_object_risk": False,
            "target_push_away_risk": False,
            "out_of_workspace_risk": False,
            "drop_risk": False,
            "no_progress_risk": False,
            "irreversible_risk": False,
        },
        "task_progress": 0.0,
        "success": False,
        "failure_reason": None,
    }

