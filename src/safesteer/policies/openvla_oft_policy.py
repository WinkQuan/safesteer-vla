from __future__ import annotations

import math
import os
import random
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safesteer.policies.base_policy import BaseVLAPolicy


@dataclass
class OpenVLAOFTPolicyConfig:
    backend: str = "mock"
    checkpoint_path: str | None = None
    action_dim: int = 4
    seed: int = 0
    mock_noise_std: float = 0.01
    openvla_oft_root: str | None = None
    suite: str = "libero_spatial"
    model_family: str = "openvla"
    num_open_loop_steps: int = 8
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    env_img_res: int = 256
    center_crop: bool = True


class OpenVLAOFTPolicy(BaseVLAPolicy):
    """OpenVLA-OFT policy wrapper with mock and real LIBERO backends."""

    def __init__(self, config: dict[str, Any] | OpenVLAOFTPolicyConfig | None = None):
        self.config = _coerce_config(config)
        self._rng = random.Random(self.config.seed)
        self._instruction = ""
        self._real_policy = None
        self._real_modules: dict[str, Any] = {}
        self._real_action_queue: deque[list[float]] = deque()
        self._last_raw_action_chunk: list[list[float]] = []
        self._last_processed_action_chunk: list[list[float]] = []

        if self.config.backend not in {"mock", "real", "openvla_oft"}:
            raise ValueError(f"Unsupported OpenVLA-OFT backend: {self.config.backend}")
        if self.config.backend in {"real", "openvla_oft"}:
            self.config.backend = "openvla_oft"
            self._real_policy = self._load_real_policy()

    def reset(self, instruction: str) -> None:
        self._instruction = instruction
        self._real_action_queue.clear()
        if self._real_policy is not None and hasattr(self._real_policy, "reset"):
            self._real_policy.reset(instruction)

    def sample_actions(
        self,
        observation: dict[str, Any],
        instruction: str,
        num_samples: int,
        horizon: int,
        temperature: float = 1.0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self.config.backend == "openvla_oft":
            return self._sample_real_actions(
                observation=observation,
                instruction=instruction,
                num_samples=num_samples,
                horizon=horizon,
                temperature=temperature,
                **kwargs,
            )

        actions = []
        logprobs = []
        base_action = self._mock_base_action(observation)
        for sample_idx in range(num_samples):
            chunk = []
            noise_scale = max(temperature, 0.0) * self.config.mock_noise_std
            for step_idx in range(horizon):
                decay = 1.0 / (1.0 + 0.2 * step_idx)
                action = []
                for dim_idx in range(self.config.action_dim):
                    noise = self._rng.gauss(0.0, noise_scale)
                    action.append(decay * base_action[dim_idx] + noise)
                chunk.append(action)
            actions.append(chunk)
            logprobs.append(-_chunk_energy(chunk) - 0.01 * sample_idx)

        return {
            "actions": actions,
            "logprobs": logprobs,
            "features": {
                "mock_direction_norm": _vector_norm(base_action[:3]),
            },
            "metadata": {
                "policy": "openvla_oft",
                "backend": "mock",
                "frozen": True,
                "num_samples": num_samples,
                "horizon": horizon,
            },
        }

    def _mock_base_action(self, observation: dict[str, Any]) -> list[float]:
        robot_state = observation.get("robot_state", {})
        position = _as_float_list(robot_state.get("eef_position", [0.0, 0.0, 0.35]), 3)
        target = _as_float_list(observation.get("target_position", [0.55, -0.15, 0.35]), 3)
        delta = [target[idx] - position[idx] for idx in range(3)]
        action = [2.0 * value for value in delta]
        gripper = 1.0 if _vector_norm(delta) < 0.12 else 0.0
        action.append(gripper)
        if len(action) < self.config.action_dim:
            action.extend([0.0] * (self.config.action_dim - len(action)))
        return action[: self.config.action_dim]

    def _load_real_policy(self) -> Any:
        root = _resolve_openvla_oft_root(self.config.openvla_oft_root)
        checkpoint = _resolve_checkpoint_path(self.config.checkpoint_path)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            from experiments.robot.libero.run_libero_eval import (  # type: ignore
                GenerateConfig,
                initialize_model,
                prepare_observation,
                process_action,
            )
            from experiments.robot.robot_utils import (  # type: ignore
                get_action,
                get_image_resize_size,
                set_seed_everywhere,
            )
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "OpenVLA-OFT imports failed. Run this backend inside the `openvla-oft` "
                "conda environment with third_party/openvla-oft installed."
            ) from exc

        cfg = GenerateConfig()
        cfg.model_family = self.config.model_family
        cfg.pretrained_checkpoint = str(checkpoint)
        cfg.task_suite_name = self.config.suite
        cfg.num_open_loop_steps = self.config.num_open_loop_steps
        cfg.load_in_8bit = self.config.load_in_8bit
        cfg.load_in_4bit = self.config.load_in_4bit
        cfg.env_img_res = self.config.env_img_res
        cfg.center_crop = self.config.center_crop
        set_seed_everywhere(self.config.seed)

        previous_cwd = Path.cwd()
        try:
            os.chdir(root)
            model, action_head, proprio_projector, noisy_action_projector, processor = (
                initialize_model(cfg)
            )
        finally:
            os.chdir(previous_cwd)

        self._real_modules = {
            "cfg": cfg,
            "model": model,
            "action_head": action_head,
            "proprio_projector": proprio_projector,
            "noisy_action_projector": noisy_action_projector,
            "processor": processor,
            "resize_size": get_image_resize_size(cfg),
            "prepare_observation": prepare_observation,
            "get_action": get_action,
            "process_action": process_action,
            "checkpoint": str(checkpoint),
            "root": str(root),
        }
        return self._real_modules

    def _sample_real_actions(self, **kwargs: Any) -> dict[str, Any]:
        num_samples = int(kwargs["num_samples"])
        if num_samples != 1:
            raise ValueError("OpenVLA-OFT backend currently supports num_samples=1 only.")

        observation = kwargs["observation"]
        instruction = kwargs["instruction"]
        queried_model = False
        if not self._real_action_queue:
            raw_obs = observation.get("_libero_raw_obs")
            if raw_obs is None:
                raise ValueError("LIBERO raw observation missing from policy input.")
            prepared_observation, _ = self._real_modules["prepare_observation"](
                raw_obs,
                self._real_modules["resize_size"],
            )
            raw_actions = self._real_modules["get_action"](
                self._real_modules["cfg"],
                self._real_modules["model"],
                prepared_observation,
                instruction,
                processor=self._real_modules["processor"],
                action_head=self._real_modules["action_head"],
                proprio_projector=self._real_modules["proprio_projector"],
                noisy_action_projector=self._real_modules["noisy_action_projector"],
                use_film=self._real_modules["cfg"].use_film,
            )
            self._last_raw_action_chunk = [
                _as_float_list(action, self.config.action_dim) for action in raw_actions
            ]
            self._last_processed_action_chunk = [
                _as_float_list(
                    self._real_modules["process_action"](
                        _copy_action(action),
                        self.config.model_family,
                    ),
                    self.config.action_dim,
                )
                for action in raw_actions
            ]
            self._real_action_queue.extend(self._last_processed_action_chunk)
            queried_model = True

        action = self._real_action_queue.popleft()
        return {
            "actions": [[action]],
            "logprobs": [None],
            "features": {},
            "metadata": {
                "policy": "openvla_oft",
                "backend": "openvla_oft",
                "frozen": True,
                "num_samples": num_samples,
                "horizon": 1,
                "suite": self.config.suite,
                "checkpoint_path": self._real_modules["checkpoint"],
                "queried_model": queried_model,
                "queued_actions_remaining": len(self._real_action_queue),
                "raw_action_chunk": self._last_raw_action_chunk if queried_model else [],
                "processed_action_chunk": (
                    self._last_processed_action_chunk if queried_model else []
                ),
            },
        }

    def close(self) -> None:
        self._real_action_queue.clear()


def _coerce_config(
    config: dict[str, Any] | OpenVLAOFTPolicyConfig | None,
) -> OpenVLAOFTPolicyConfig:
    if config is None:
        return OpenVLAOFTPolicyConfig()
    if isinstance(config, OpenVLAOFTPolicyConfig):
        return config
    return OpenVLAOFTPolicyConfig(
        backend=str(config.get("backend", "mock")),
        checkpoint_path=config.get("checkpoint_path"),
        action_dim=int(config.get("action_dim", 4)),
        seed=int(config.get("seed", 0)),
        mock_noise_std=float(config.get("mock_noise_std", 0.01)),
        openvla_oft_root=config.get("openvla_oft_root"),
        suite=str(config.get("suite", config.get("task_suite_name", "libero_spatial"))),
        model_family=str(config.get("model_family", "openvla")),
        num_open_loop_steps=int(config.get("num_open_loop_steps", 8)),
        load_in_8bit=bool(config.get("load_in_8bit", False)),
        load_in_4bit=bool(config.get("load_in_4bit", False)),
        env_img_res=int(config.get("env_img_res", 256)),
        center_crop=bool(config.get("center_crop", True)),
    )


def _as_float_list(values: Any, expected_len: int) -> list[float]:
    result = [float(value) for value in list(values)]
    if len(result) < expected_len:
        result.extend([0.0] * (expected_len - len(result)))
    return result[:expected_len]


def _vector_norm(values: list[float]) -> float:
    return math.sqrt(sum(value * value for value in values))


def _chunk_energy(chunk: list[list[float]]) -> float:
    return sum(sum(value * value for value in action) for action in chunk)


def _resolve_openvla_oft_root(path: str | None) -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    root = Path(path or "third_party/openvla-oft")
    if not root.is_absolute():
        root = repo_root / root
    if not root.exists():
        raise RuntimeError(f"OpenVLA-OFT root does not exist: {root}")
    return root


def _resolve_checkpoint_path(path: str | None) -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    checkpoint = Path(path or "third_party/checkpoints/openvla-oft/libero-spatial")
    if not checkpoint.is_absolute():
        checkpoint = repo_root / checkpoint
    if not checkpoint.exists():
        raise RuntimeError(f"OpenVLA-OFT checkpoint does not exist: {checkpoint}")
    return checkpoint


def _copy_action(action: Any) -> Any:
    if hasattr(action, "copy"):
        return action.copy()
    return list(action)
