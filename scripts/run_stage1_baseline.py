#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.data.rollout_buffer import RolloutBuffer
from safesteer.envs.libero_env import LiberoEnv
from safesteer.evaluation.metrics import compute_stage1_metrics
from safesteer.policies.openvla_oft_policy import OpenVLAOFTPolicy
from safesteer.utils.config import apply_overrides, dump_yaml, load_config
from safesteer.utils.logging import setup_logging
from safesteer.utils.seed import set_seed
from safesteer.utils.timer import elapsed_ms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run stage-1 OpenVLA-OFT LIBERO baseline.")
    parser.add_argument(
        "--config",
        default="configs/experiment/stage1_openvla_oft_libero.yaml",
        help="Path to an experiment YAML config.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override config values with dotted key=value, e.g. rollout.num_episodes=1.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args.override)
    run_cfg = config.get("run", {})
    seed = int(run_cfg.get("seed", 0))
    set_seed(seed)

    output_dir = Path(run_cfg.get("output_root", "outputs")) / str(
        run_cfg.get("name", "stage1_openvla_oft_libero")
    )
    if output_dir.exists() and not bool(run_cfg.get("overwrite", True)):
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "rollouts").mkdir(parents=True, exist_ok=True)
    dump_yaml(config, output_dir / "config.yaml")

    logger = setup_logging(output_dir, config.get("logging", {}).get("level", "INFO"))
    logger.info("Starting stage-1 baseline run")
    logger.info("Output directory: %s", output_dir)

    env_cfg = dict(config.get("env", {}))
    policy_cfg = dict(config.get("policy", {}))
    env_cfg.setdefault("seed", seed)
    policy_cfg.setdefault("seed", seed)

    env = LiberoEnv(env_cfg)
    policy = OpenVLAOFTPolicy(policy_cfg)
    rollout_cfg = config.get("rollout", {})
    num_episodes = int(rollout_cfg.get("num_episodes", 1))
    task_ids = list(env_cfg.get("task_ids", ["mock_pick_place"]))

    buffer = RolloutBuffer()

    for episode_idx in range(num_episodes):
        episode_id = f"episode_{episode_idx + 1:06d}"
        task_id = str(task_ids[episode_idx % len(task_ids)])
        observation = env.reset(task_id=task_id)
        instruction = env.get_task_instruction()
        policy.reset(instruction)
        buffer.start_episode(episode_id, task_id, instruction)
        logger.info("Episode %s started: task=%s", episode_id, task_id)

        done = False
        last_info: dict[str, Any] = {"success": False, "failure_reason": None}
        while not done:
            step_idx = int(observation.get("step", 0))
            with elapsed_ms() as timer:
                policy_outputs = policy.sample_actions(
                    observation=observation,
                    instruction=instruction,
                    num_samples=int(policy_cfg.get("num_samples", 1)),
                    horizon=int(policy_cfg.get("horizon", 1)),
                    temperature=float(policy_cfg.get("temperature", 1.0)),
                )
            action_chunk = policy_outputs["actions"][0]
            action = action_chunk[0]
            next_observation, reward, done, info = env.step(action)
            last_info = info

            transition = {
                "episode_id": episode_id,
                "t": step_idx,
                "instruction": instruction,
                "observation": observation if rollout_cfg.get("save_observations", True) else {},
                "action": action,
                "action_chunk": action_chunk,
                "next_observation": (
                    next_observation if rollout_cfg.get("save_observations", True) else {}
                ),
                "reward": reward,
                "done": done,
                "success": bool(info.get("success", False)),
                "risk_labels": dict(info.get("risk_labels", {})),
                "task_progress": float(info.get("task_progress", 0.0)),
                "metadata": {
                    "inference_latency_ms": timer["elapsed_ms"],
                    "policy_metadata": dict(policy_outputs.get("metadata", {})),
                    "selected_candidate": 0,
                    "selected_logprob": _first_or_none(policy_outputs.get("logprobs")),
                },
            }
            buffer.add_transition(transition)
            observation = next_observation

        episode = buffer.end_episode(
            success=bool(last_info.get("success", False)),
            failure_reason=last_info.get("failure_reason"),
            metadata={"final_task_progress": env.compute_task_progress()},
        )
        buffer.save_episode_pickle(episode, output_dir / "rollouts")
        logger.info(
            "Episode %s finished: success=%s length=%d return=%.3f",
            episode_id,
            episode.success,
            episode.length,
            episode.total_reward,
        )

    buffer.save_summary_csv(output_dir / "rollout_summary.csv")
    metrics = compute_stage1_metrics(buffer.episodes)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, sort_keys=True)
        file.write("\n")

    logger.info("Metrics: %s", json.dumps(metrics, sort_keys=True))
    logger.info("Stage-1 baseline run complete")


def _first_or_none(values: Any) -> Any:
    if values is None:
        return None
    return values[0] if len(values) > 0 else None


if __name__ == "__main__":
    main()

