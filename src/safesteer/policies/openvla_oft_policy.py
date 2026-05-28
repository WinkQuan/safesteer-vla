from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from safesteer.policies.base_policy import BaseVLAPolicy


@dataclass
class OpenVLAOFTPolicyConfig:
    backend: str = "mock"
    checkpoint_path: str | None = None
    action_dim: int = 4
    seed: int = 0
    mock_noise_std: float = 0.01


class OpenVLAOFTPolicy(BaseVLAPolicy):
    """OpenVLA-OFT policy wrapper.

    Stage 1 ships a deterministic mock backend so the evaluation pipeline can
    run before the real OpenVLA-OFT package and checkpoints are installed.
    """

    def __init__(self, config: dict[str, Any] | OpenVLAOFTPolicyConfig | None = None):
        self.config = _coerce_config(config)
        self._rng = random.Random(self.config.seed)
        self._instruction = ""
        self._real_policy = None

        if self.config.backend not in {"mock", "real"}:
            raise ValueError(f"Unsupported OpenVLA-OFT backend: {self.config.backend}")
        if self.config.backend == "real":
            self._real_policy = self._load_real_policy()

    def reset(self, instruction: str) -> None:
        self._instruction = instruction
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
        if self.config.backend == "real":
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
        raise RuntimeError(
            "Real OpenVLA-OFT backend is not wired yet. Install OpenVLA-OFT, then "
            "connect its checkpoint loading here while keeping BaseVLAPolicy stable."
        )

    def _sample_real_actions(self, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError(
            "Real OpenVLA-OFT sampling is not wired yet. Use backend: mock for "
            "stage-1 smoke tests or add the adapter in OpenVLAOFTPolicy."
        )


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

