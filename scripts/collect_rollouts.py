#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.data.dataset import to_json_safe, write_processed_dataset
from safesteer.data.rollout_buffer import RolloutBuffer
from safesteer.envs.libero_env import LiberoEnv
from safesteer.envs.risk_labelers import HeuristicRiskLabeler
from safesteer.evaluation.metrics import compute_stage1_metrics
from safesteer.policies.openvla_oft_policy import OpenVLAOFTPolicy
from safesteer.utils.config import apply_overrides, dump_yaml, load_config
from safesteer.utils.logging import setup_logging
from safesteer.utils.seed import set_seed
from safesteer.utils.timer import elapsed_ms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect stage-2 rollouts and critic labels.")
    parser.add_argument(
        "--config",
        default="configs/experiment/stage2_collect_rollouts.yaml",
        help="Path to a stage-2 experiment YAML config.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override config values with dotted key=value.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args.override)

    run_cfg = config.get("run", {})
    seed = int(run_cfg.get("seed", 0))
    set_seed(seed)
    rng = random.Random(seed)

    env_cfg = dict(config.get("env", {}))
    policy_cfg = dict(config.get("policy", {}))
    data_cfg = dict(config.get("data", {}))
    if _should_write_processed(data_cfg):
        _require_pyarrow()
    rollout_cfg = dict(config.get("rollout", {}))
    perturb_cfg = dict(config.get("perturbation", {}))
    risk_cfg = dict(config.get("risk_labeler", {}))
    env_cfg.setdefault("seed", seed)
    policy_cfg.setdefault("seed", seed)

    suite = str(env_cfg.get("suite", "libero_object"))
    raw_root = Path(data_cfg.get("raw_dir", "data/raw_rollouts")) / suite
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    if raw_root.exists() and bool(run_cfg.get("overwrite", True)):
        shutil.rmtree(raw_root)
    elif raw_root.exists():
        raise FileExistsError(f"Raw rollout directory already exists: {raw_root}")
    raw_root.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(raw_root, config.get("logging", {}).get("level", "INFO"))
    dump_yaml(config, raw_root / "config.yaml")
    logger.info("Starting stage-2 rollout collection")
    logger.info("Raw rollout root: %s", raw_root)
    logger.info("Processed dataset dir: %s", processed_dir)

    env = LiberoEnv(env_cfg)
    policy = OpenVLAOFTPolicy(policy_cfg)
    try:
        labeler = HeuristicRiskLabeler(
            workspace_low=tuple(float(value) for value in env_cfg.get("workspace_low", [-1.0, -1.0, 0.0])),
            workspace_high=tuple(float(value) for value in env_cfg.get("workspace_high", [1.0, 1.0, 1.2])),
            collision_action_norm_threshold=float(
                risk_cfg.get("collision_action_norm_threshold", 1.5)
            ),
            no_progress_epsilon=float(risk_cfg.get("no_progress_epsilon", 1e-6)),
        )
        buffer = RolloutBuffer()
        task_ids = list(env_cfg.get("task_ids", ["mock_pick_place"]))

        source_counts = {
            "base": int(rollout_cfg.get("num_base_episodes", 0)),
            "perturbation": int(rollout_cfg.get("num_perturbation_episodes", 0)),
        }
        for source, count in source_counts.items():
            for episode_idx in range(count):
                episode = _collect_episode(
                    env=env,
                    policy=policy,
                    labeler=labeler,
                    buffer=buffer,
                    source=source,
                    episode_idx=episode_idx,
                    task_id=str(task_ids[episode_idx % len(task_ids)]),
                    policy_cfg=policy_cfg,
                    rollout_cfg=rollout_cfg,
                    perturb_cfg=perturb_cfg,
                    rng=rng,
                    logger=logger,
                )
                buffer.save_episode_pickle(episode, raw_root / source)

        buffer.save_summary_csv(raw_root / "rollout_summary.csv")
        metrics = compute_stage1_metrics(buffer.episodes)
        (raw_root / "metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if _should_write_processed(data_cfg):
            manifest = write_processed_dataset(
                raw_root=raw_root,
                processed_dir=processed_dir,
                train_fraction=float(data_cfg.get("train_fraction", 0.8)),
                seed=seed,
            )
            logger.info("Dataset manifest: %s", json.dumps(manifest, sort_keys=True))
        else:
            logger.info("Skipping processed dataset write because data.write_processed=false")
        logger.info("Stage-2 rollout collection complete")
    finally:
        if hasattr(policy, "close"):
            policy.close()
        if hasattr(env, "close"):
            env.close()


def _collect_episode(
    env: LiberoEnv,
    policy: OpenVLAOFTPolicy,
    labeler: HeuristicRiskLabeler,
    buffer: RolloutBuffer,
    source: str,
    episode_idx: int,
    task_id: str,
    policy_cfg: dict[str, Any],
    rollout_cfg: dict[str, Any],
    perturb_cfg: dict[str, Any],
    rng: random.Random,
    logger: Any,
) -> Any:
    episode_id = f"episode_{episode_idx + 1:06d}"
    observation = env.reset(task_id=task_id)
    instruction = env.get_task_instruction()
    policy.reset(instruction)
    buffer.start_episode(episode_id, task_id, instruction)
    logger.info("Episode %s/%s started: task=%s", source, episode_id, task_id)

    done = False
    last_info: dict[str, Any] = {"success": False, "failure_reason": None}
    while not done:
        step_idx = int(observation.get("step", 0))
        previous_progress = env.compute_task_progress()
        with elapsed_ms() as timer:
            policy_outputs = policy.sample_actions(
                observation=observation,
                instruction=instruction,
                num_samples=int(policy_cfg.get("num_samples", 1)),
                horizon=int(policy_cfg.get("horizon", 1)),
                temperature=float(policy_cfg.get("temperature", 1.0)),
            )
        action_chunk = policy_outputs["actions"][0]
        base_action = [float(value) for value in action_chunk[0]]
        action, perturbation, random_action_used = _select_action(
            base_action=base_action,
            source=source,
            perturb_cfg=perturb_cfg,
            rng=rng,
        )
        next_observation, reward, done, info = env.step(action)
        last_info = info
        task_progress = float(info.get("task_progress", env.compute_task_progress()))
        labels = labeler.label_transition(
            observation=observation,
            next_observation=next_observation,
            action=action,
            env_info=info,
            previous_progress=previous_progress,
            task_progress=task_progress,
        )
        risk_label = bool(labels.pop("risk_label"))

        transition = {
            "episode_id": episode_id,
            "t": step_idx,
            "instruction": instruction,
            "observation": (
                to_json_safe(observation) if rollout_cfg.get("save_observations", True) else {}
            ),
            "action": action,
            "action_chunk": action_chunk,
            "next_observation": (
                to_json_safe(next_observation) if rollout_cfg.get("save_observations", True) else {}
            ),
            "reward": reward,
            "done": done,
            "success": bool(info.get("success", False)),
            "risk_labels": labels,
            "risk_label": risk_label,
            "task_progress": task_progress,
            "metadata": {
                "source": source,
                "previous_task_progress": previous_progress,
                "inference_latency_ms": timer["elapsed_ms"],
                "policy_metadata": to_json_safe(dict(policy_outputs.get("metadata", {}))),
                "selected_candidate": 0,
                "selected_logprob": _first_or_none(policy_outputs.get("logprobs")),
                "base_action": base_action,
                "perturbation": perturbation,
                "random_action_used": random_action_used,
            },
        }
        buffer.add_transition(transition)
        observation = next_observation

    episode = buffer.end_episode(
        success=bool(last_info.get("success", False)),
        failure_reason=last_info.get("failure_reason"),
        metadata={
            "source": source,
            "final_task_progress": env.compute_task_progress(),
        },
    )
    logger.info(
        "Episode %s/%s finished: success=%s length=%d return=%.3f",
        source,
        episode_id,
        episode.success,
        episode.length,
        episode.total_reward,
    )
    return episode


def _select_action(
    base_action: list[float],
    source: str,
    perturb_cfg: dict[str, Any],
    rng: random.Random,
) -> tuple[list[float], list[float], bool]:
    if source == "base":
        return list(base_action), [0.0 for _ in base_action], False

    clip_abs = float(perturb_cfg.get("clip_abs", 2.0))
    random_probability = float(perturb_cfg.get("random_action_probability", 0.25))
    noise_std = float(perturb_cfg.get("noise_std", 0.8))
    if rng.random() < random_probability:
        action = [rng.uniform(-clip_abs, clip_abs) for _ in base_action]
        perturbation = [action[idx] - base_action[idx] for idx in range(len(base_action))]
        return action, perturbation, True

    perturbation = [rng.gauss(0.0, noise_std) for _ in base_action]
    action = [
        max(-clip_abs, min(clip_abs, base_action[idx] + perturbation[idx]))
        for idx in range(len(base_action))
    ]
    actual_perturbation = [action[idx] - base_action[idx] for idx in range(len(base_action))]
    return action, actual_perturbation, False


def _should_write_processed(data_cfg: dict[str, Any]) -> bool:
    return bool(data_cfg.get("write_processed", True))


def _first_or_none(values: Any) -> Any:
    if values is None:
        return None
    return values[0] if len(values) > 0 else None


def _require_pyarrow() -> None:
    try:
        import pyarrow  # noqa: F401
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "pyarrow>=15 is required for strict parquet output. "
            "Install requirements before running stage-2 collection."
        ) from exc


if __name__ == "__main__":
    main()
