from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


@dataclass
class ActionSamplerConfig:
    num_candidates: int = 8
    noise_std: float = 0.35
    clip_abs: float = 2.0
    random_action_probability: float = 0.0
    action_dim: int = 7
    seed: int = 0
    policy_num_samples: int = 1
    policy_horizon: int = 1
    policy_temperature: float = 0.0


class ActionSampler:
    """Create SafeSteer candidate actions from one frozen policy query."""

    def __init__(self, config: dict[str, Any] | ActionSamplerConfig | None = None) -> None:
        self.config = _coerce_config(config)
        if self.config.num_candidates < 1:
            raise ValueError("num_candidates must be at least 1.")
        self._rng = random.Random(self.config.seed)

    def sample(
        self,
        policy: Any,
        observation: dict[str, Any],
        instruction: str,
    ) -> dict[str, Any]:
        policy_outputs = policy.sample_actions(
            observation=observation,
            instruction=instruction,
            num_samples=self.config.policy_num_samples,
            horizon=self.config.policy_horizon,
            temperature=self.config.policy_temperature,
        )
        actions = policy_outputs.get("actions", [])
        if not actions:
            raise ValueError("Policy returned no action candidates.")
        base_chunk = _coerce_action_chunk(actions[0], self.config.action_dim)
        if not base_chunk:
            raise ValueError("Policy returned an empty base action chunk.")
        base_action = base_chunk[0]

        candidates = [
            {
                "candidate_id": 0,
                "source": "base",
                "action": list(base_action),
                "action_chunk": [list(action) for action in base_chunk],
                "perturbation": [0.0 for _ in base_action],
                "random_action_used": False,
            }
        ]
        for candidate_id in range(1, self.config.num_candidates):
            action, perturbation, random_action_used = self._perturb(base_action)
            action_chunk = [list(action)] + [list(action_row) for action_row in base_chunk[1:]]
            candidates.append(
                {
                    "candidate_id": candidate_id,
                    "source": "perturbation",
                    "action": action,
                    "action_chunk": action_chunk,
                    "perturbation": perturbation,
                    "random_action_used": random_action_used,
                }
            )

        return {
            "candidates": candidates,
            "base_action": list(base_action),
            "policy_outputs": policy_outputs,
        }

    def _perturb(self, base_action: list[float]) -> tuple[list[float], list[float], bool]:
        clip_abs = float(self.config.clip_abs)
        if self._rng.random() < self.config.random_action_probability:
            action = [self._rng.uniform(-clip_abs, clip_abs) for _ in base_action]
            perturbation = [action[idx] - base_action[idx] for idx in range(len(base_action))]
            return action, perturbation, True

        perturbation = [self._rng.gauss(0.0, self.config.noise_std) for _ in base_action]
        action = [
            max(-clip_abs, min(clip_abs, base_action[idx] + perturbation[idx]))
            for idx in range(len(base_action))
        ]
        actual_perturbation = [action[idx] - base_action[idx] for idx in range(len(base_action))]
        return action, actual_perturbation, False


def _coerce_config(
    config: dict[str, Any] | ActionSamplerConfig | None,
) -> ActionSamplerConfig:
    if config is None:
        return ActionSamplerConfig()
    if isinstance(config, ActionSamplerConfig):
        return config
    return ActionSamplerConfig(
        num_candidates=int(config.get("num_candidates", 8)),
        noise_std=float(config.get("noise_std", 0.35)),
        clip_abs=float(config.get("clip_abs", 2.0)),
        random_action_probability=float(config.get("random_action_probability", 0.0)),
        action_dim=int(config.get("action_dim", 7)),
        seed=int(config.get("seed", 0)),
        policy_num_samples=int(config.get("policy_num_samples", 1)),
        policy_horizon=int(config.get("policy_horizon", 1)),
        policy_temperature=float(config.get("policy_temperature", 0.0)),
    )


def _coerce_action_chunk(value: Any, action_dim: int) -> list[list[float]]:
    if not isinstance(value, (list, tuple)):
        return []
    if value and all(isinstance(item, (int, float)) for item in value):
        return [_fixed_action(value, action_dim)]
    return [_fixed_action(action, action_dim) for action in value]


def _fixed_action(value: Any, action_dim: int) -> list[float]:
    if not isinstance(value, (list, tuple)):
        values: list[Any] = []
    else:
        values = list(value)
    result = []
    for item in values[:action_dim]:
        result.append(float(item))
    if len(result) < action_dim:
        result.extend([0.0] * (action_dim - len(result)))
    return result
