from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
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
    task_order_index: int = 0
    num_steps_wait: int = 10
    env_img_res: int = 256
    initial_state_index: int = 0
    openvla_oft_root: str | None = None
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
        self._libero = None
        self._task_suite = None
        self._real_env = None
        self._real_task_index: int | None = None
        self._real_task = None
        self._real_task_description = ""
        self._real_obs = None

        if self.config.backend not in {"mock", "libero", "real"}:
            raise ValueError(f"Unsupported LIBERO backend: {self.config.backend}")
        if self.config.backend in {"libero", "real"}:
            self.config.backend = "libero"
            self._load_libero_backend()

    def reset(self, task_id: str | None = None) -> dict[str, Any]:
        if self.config.backend == "libero":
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
        if self.config.backend == "libero":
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
        if self.config.backend == "libero":
            return self._real_task_description
        task_name = self._task_id.replace("_", " ")
        return f"Move the gripper to complete {task_name}."

    def compute_task_progress(self) -> float:
        if self.config.backend == "libero":
            return float(self._last_progress)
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

    def _load_libero_backend(self) -> None:
        root = _resolve_openvla_oft_root(self.config.openvla_oft_root)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            from experiments.robot.libero.libero_utils import (  # type: ignore
                get_libero_dummy_action,
                get_libero_env,
                quat2axisangle,
            )
            from experiments.robot.libero.run_libero_eval import TASK_MAX_STEPS  # type: ignore
            from libero.libero import benchmark  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "LIBERO/OpenVLA-OFT imports failed. Run this backend inside the "
                "`openvla-oft` conda environment with third_party/openvla-oft installed."
            ) from exc

        benchmark_dict = benchmark.get_benchmark_dict()
        if self.config.suite not in benchmark_dict:
            raise ValueError(f"Unsupported LIBERO suite: {self.config.suite}")
        self._task_suite = benchmark_dict[self.config.suite](
            task_order_index=self.config.task_order_index
        )
        self._libero = {
            "get_env": get_libero_env,
            "dummy_action": get_libero_dummy_action,
            "quat2axisangle": quat2axisangle,
            "max_steps": TASK_MAX_STEPS.get(self.config.suite, self.config.max_steps),
        }

    def _real_reset(self, task_id: str | None = None) -> dict[str, Any]:
        task_index = _parse_task_index(task_id or self.config.task_ids[0])
        if self._task_suite is None or self._libero is None:
            raise RuntimeError("LIBERO backend was not initialized.")
        if task_index < 0 or task_index >= self._task_suite.n_tasks:
            raise ValueError(f"LIBERO task index {task_index} out of range.")

        if self._real_env is None or self._real_task_index != task_index:
            self.close()
            self._real_task = self._task_suite.get_task(task_index)
            self._real_env, self._real_task_description = self._libero["get_env"](
                self._real_task,
                "openvla",
                resolution=self.config.env_img_res,
            )
            self._real_task_index = task_index

        initial_states = self._task_suite.get_task_init_states(task_index)
        state_index = self.config.initial_state_index % len(initial_states)
        self._real_env.reset()
        obs = self._real_env.set_init_state(initial_states[state_index])
        dummy_action = self._libero["dummy_action"]("openvla")
        for _ in range(self.config.num_steps_wait):
            obs, _, _, _ = self._real_env.step(dummy_action)

        self._step_idx = 0
        self._task_id = str(task_index)
        self._real_obs = obs
        self._last_progress = 0.0
        self._last_risk_info = _empty_risk_info()
        return self._real_observation(obs)

    def _real_step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self._real_env is None or self._real_obs is None or self._libero is None:
            raise RuntimeError("Call reset() before stepping the LIBERO backend.")

        action_vec = _as_float_vector(action, 7)
        obs, reward, env_done, raw_info = self._real_env.step(action_vec)
        self._step_idx += 1
        success = bool(env_done)
        max_steps = int(self.config.max_steps or self._libero["max_steps"])
        timeout = self._step_idx >= max_steps and not success
        done = success or timeout
        progress = 1.0 if success else 0.0
        failure_reason = "timeout" if timeout else None

        risk_labels = _empty_risk_info()["risk_labels"]
        self._real_obs = obs
        self._last_progress = progress
        self._last_risk_info = {
            "risk_labels": risk_labels,
            "task_progress": progress,
            "task_progress_available": False,
            "success": success,
            "failure_reason": failure_reason,
        }

        info = {
            "task_id": str(self._real_task_index),
            "task_index": self._real_task_index,
            "success": success,
            "failure_reason": failure_reason,
            "task_progress": progress,
            "task_progress_available": False,
            "risk_labels": risk_labels,
            "step": self._step_idx,
            "raw_info": _compact_raw_info(raw_info),
        }
        return self._real_observation(obs), float(reward), done, info

    def _real_observation(self, obs: Any) -> dict[str, Any]:
        quat2axisangle = self._libero["quat2axisangle"]
        eef_pos = _as_float_vector(obs.get("robot0_eef_pos", [0.0, 0.0, 0.0]), 3)
        eef_quat = obs.get("robot0_eef_quat", [0.0, 0.0, 0.0, 1.0])
        gripper_qpos = _as_float_vector(obs.get("robot0_gripper_qpos", [0.0, 0.0]), 2)
        if hasattr(eef_quat, "copy"):
            eef_quat_for_axis_angle = eef_quat.copy()
        else:
            eef_quat_for_axis_angle = list(eef_quat)
        axis_angle = [float(value) for value in quat2axisangle(eef_quat_for_axis_angle)]
        image = obs.get("agentview_image")
        wrist_image = obs.get("robot0_eye_in_hand_image")
        return {
            "backend": "libero",
            "suite": self.config.suite,
            "task_id": str(self._real_task_index),
            "task_index": self._real_task_index,
            "task_name": getattr(self._real_task, "name", None),
            "instruction": self._real_task_description,
            "step": self._step_idx,
            "robot_state": {
                "eef_position": eef_pos,
                "eef_axis_angle": axis_angle,
                "gripper_qpos": gripper_qpos,
            },
            "image": _image_metadata(image, "agentview_image"),
            "wrist_image": _image_metadata(wrist_image, "robot0_eye_in_hand_image"),
            "_libero_raw_obs": obs,
        }

    def close(self) -> None:
        if self._real_env is not None and hasattr(self._real_env, "close"):
            try:
                self._real_env.close()
            except Exception:
                pass
        self._real_env = None
        self._real_obs = None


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
        task_order_index=int(config.get("task_order_index", 0)),
        num_steps_wait=int(config.get("num_steps_wait", 10)),
        env_img_res=int(config.get("env_img_res", 256)),
        initial_state_index=int(config.get("initial_state_index", 0)),
        openvla_oft_root=config.get("openvla_oft_root"),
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


def _resolve_openvla_oft_root(path: str | None) -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    root = Path(path or "third_party/openvla-oft")
    if not root.is_absolute():
        root = repo_root / root
    if not root.exists():
        raise RuntimeError(f"OpenVLA-OFT root does not exist: {root}")
    return root


def _parse_task_index(task_id: Any) -> int:
    if isinstance(task_id, int):
        return task_id
    return int(str(task_id))


def _image_metadata(image: Any, name: str) -> dict[str, Any]:
    shape = list(getattr(image, "shape", []))
    return {
        "type": "libero_rgb",
        "name": name,
        "height": int(shape[0]) if len(shape) >= 1 else None,
        "width": int(shape[1]) if len(shape) >= 2 else None,
        "channels": int(shape[2]) if len(shape) >= 3 else None,
    }


def _compact_raw_info(raw_info: Any) -> dict[str, Any]:
    if not isinstance(raw_info, dict):
        return {}
    result = {}
    for key, value in raw_info.items():
        if isinstance(value, (bool, int, float, str)) or value is None:
            result[str(key)] = value
    return result
