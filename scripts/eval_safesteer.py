#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.data.dataset import to_json_safe
from safesteer.envs.libero_env import LiberoEnv
from safesteer.envs.risk_labelers import HeuristicRiskLabeler
from safesteer.policies.openvla_oft_policy import OpenVLAOFTPolicy
from safesteer.steering.safesteer_agent import SafeSteerAgent
from safesteer.utils.config import apply_overrides, dump_yaml, load_config
from safesteer.utils.logging import setup_logging
from safesteer.utils.seed import set_seed
from safesteer.utils.timer import elapsed_ms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SafeSteer inference.")
    parser.add_argument(
        "--config",
        default="configs/experiment/stage4_eval_safesteer_libero_openvla.yaml",
        help="Path to a stage-4 eval YAML config.",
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
    metrics = run_eval_from_config(config)
    print(json.dumps(metrics, indent=2, sort_keys=True))


def run_eval_from_config(config: dict[str, Any]) -> dict[str, Any]:
    run_cfg = dict(config.get("run", {}))
    eval_cfg = dict(config.get("eval", {}))
    env_cfg = dict(config.get("env", {}))
    policy_cfg = dict(config.get("policy", {}))
    risk_cfg = dict(config.get("risk_labeler", {}))
    mode = str(eval_cfg.get("mode", "safesteer"))
    if mode not in {"base", "safesteer"}:
        raise ValueError(f"Unsupported Stage 4 eval mode: {mode}")

    seed = int(run_cfg.get("seed", 0))
    set_seed(seed)
    env_cfg.setdefault("seed", seed)
    policy_cfg.setdefault("seed", seed)

    output_dir = Path(run_cfg.get("output_dir", "outputs/stage4_safesteer"))
    if output_dir.exists() and bool(run_cfg.get("overwrite", True)):
        shutil.rmtree(output_dir)
    elif output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(output_dir, config.get("logging", {}).get("level", "INFO"))
    dump_yaml(config, output_dir / "config.yaml")
    logger.info("Starting Stage 4 eval: mode=%s", mode)
    logger.info("Output dir: %s", output_dir)

    env = LiberoEnv(env_cfg)
    policy = OpenVLAOFTPolicy(policy_cfg)
    agent = _build_agent(config, mode)
    labeler = HeuristicRiskLabeler(
        workspace_low=tuple(float(value) for value in env_cfg.get("workspace_low", [-1.0, -1.0, 0.0])),
        workspace_high=tuple(float(value) for value in env_cfg.get("workspace_high", [1.0, 1.0, 1.2])),
        collision_action_norm_threshold=float(
            risk_cfg.get("collision_action_norm_threshold", 1.5)
        ),
        no_progress_epsilon=float(risk_cfg.get("no_progress_epsilon", 1e-6)),
    )
    try:
        summaries, decisions = _run_eval(
            env=env,
            policy=policy,
            agent=agent,
            labeler=labeler,
            config=config,
            output_dir=output_dir,
            num_episodes=int(eval_cfg.get("num_episodes", 3)),
            mode=mode,
            logger=logger,
        )
    finally:
        if hasattr(policy, "close"):
            policy.close()
        if hasattr(env, "close"):
            env.close()

    _write_summary_csv(summaries, output_dir / "episode_summary.csv")
    metrics = _compute_metrics(summaries, decisions, mode=mode)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    logger.info("Stage 4 eval complete")
    return metrics


def _build_agent(config: dict[str, Any], mode: str) -> SafeSteerAgent | None:
    if mode == "base":
        return None
    return SafeSteerAgent.from_config(config)


def _run_eval(
    env: LiberoEnv,
    policy: OpenVLAOFTPolicy,
    agent: SafeSteerAgent | None,
    labeler: HeuristicRiskLabeler,
    config: dict[str, Any],
    output_dir: Path,
    num_episodes: int,
    mode: str,
    logger: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    env_cfg = dict(config.get("env", {}))
    policy_cfg = dict(config.get("policy", {}))
    task_ids = list(env_cfg.get("task_ids", ["0"]))
    summaries: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    decisions_path = output_dir / "decisions.jsonl"

    with decisions_path.open("w", encoding="utf-8") as decision_file:
        for episode_idx in range(num_episodes):
            task_id = str(task_ids[episode_idx % len(task_ids)])
            episode_id = f"episode_{episode_idx + 1:06d}"
            observation = env.reset(task_id=task_id)
            instruction = env.get_task_instruction()
            policy.reset(instruction)
            logger.info("Episode %s started: task=%s", episode_id, task_id)

            done = False
            length = 0
            total_reward = 0.0
            success = False
            failure_reason = None
            episode_decisions: list[dict[str, Any]] = []
            while not done:
                step_idx = int(observation.get("step", 0))
                previous_progress = env.compute_task_progress()
                with elapsed_ms() as timer:
                    if mode == "base":
                        decision = _select_base_action(
                            policy=policy,
                            observation=observation,
                            instruction=instruction,
                            policy_cfg=policy_cfg,
                        )
                    else:
                        if agent is None:
                            raise RuntimeError("SafeSteer mode requires an agent.")
                        decision = agent.select_action(
                            policy=policy,
                            observation=observation,
                            instruction=instruction,
                            task_id=task_id,
                            t=step_idx,
                        )
                next_observation, reward, done, info = env.step(decision["action"])
                total_reward += float(reward)
                length += 1
                success = bool(info.get("success", False))
                failure_reason = info.get("failure_reason")
                task_progress = float(info.get("task_progress", env.compute_task_progress()))
                labels = labeler.label_transition(
                    observation=observation,
                    next_observation=next_observation,
                    action=decision["action"],
                    env_info=info,
                    previous_progress=previous_progress,
                    task_progress=task_progress,
                )
                risk_label = bool(labels.pop("risk_label"))

                record = {
                    "episode_id": episode_id,
                    "task_id": task_id,
                    "t": step_idx,
                    "instruction": instruction,
                    "action": decision["action"],
                    "reward": float(reward),
                    "done": bool(done),
                    "success": success,
                    "failure_reason": failure_reason,
                    "task_progress": task_progress,
                    "risk_label": risk_label,
                    "risk_labels": labels,
                    "decision_latency_ms": float(timer["elapsed_ms"]),
                    "decision": decision["metadata"],
                }
                episode_decisions.append(record)
                decisions.append(record)
                decision_file.write(json.dumps(to_json_safe(record), sort_keys=True) + "\n")
                decision_file.flush()
                observation = next_observation

            summary = _episode_summary(
                episode_id=episode_id,
                task_id=task_id,
                success=success,
                length=length,
                total_reward=total_reward,
                failure_reason=failure_reason,
                decisions=episode_decisions,
            )
            summaries.append(summary)
            logger.info(
                "Episode %s finished: success=%s length=%d return=%.3f",
                episode_id,
                success,
                length,
                total_reward,
            )
    return summaries, decisions


def _select_base_action(
    policy: OpenVLAOFTPolicy,
    observation: dict[str, Any],
    instruction: str,
    policy_cfg: dict[str, Any],
) -> dict[str, Any]:
    policy_outputs = policy.sample_actions(
        observation=observation,
        instruction=instruction,
        num_samples=1,
        horizon=int(policy_cfg.get("horizon", 1)),
        temperature=float(policy_cfg.get("temperature", 0.0)),
    )
    action_chunk = _coerce_action_chunk(policy_outputs.get("actions", [[]])[0])
    if not action_chunk:
        raise ValueError("Policy returned an empty base action chunk.")
    action = list(action_chunk[0])
    candidate = {
        "candidate_id": 0,
        "source": "base",
        "action": action,
        "action_chunk": action_chunk,
        "perturbation": [0.0 for _ in action],
        "random_action_used": False,
        "success_prob": 0.0,
        "risk_prob": 0.0,
        "lang_consistency_prob": 0.0,
        "score": 0.0,
        "action_delta": 0.0,
        "passed_risk_filter": True,
        "eligible_for_selection": True,
        "selected": True,
    }
    metadata = {
        "base_action": action,
        "selected_candidate": 0,
        "selected_action": action,
        "selected_score": 0.0,
        "candidates": [candidate],
        "ranked_candidates": [candidate],
        "risk_filter": {
            "candidate_ids": [0],
            "filtered_candidate_ids": [],
            "fallback": False,
            "fallback_reason": None,
            "risk_threshold": None,
            "max_action_delta": None,
            "risk_filtered_candidate_ids": [],
            "action_delta_filtered_candidate_ids": [],
        },
        "fallback": False,
        "fallback_reason": None,
        "filtered_candidate_count": 0,
        "base_score": 0.0,
        "best_non_base_score": None,
        "base_switch_margin": 0.0,
        "base_switch_blocked": False,
        "unconstrained_selected_candidate": 0,
        "deviation_weight": 0.0,
        "max_action_delta": None,
        "policy_metadata": dict(policy_outputs.get("metadata", {})),
    }
    return {
        "action": action,
        "selected_candidate": candidate,
        "candidates": [candidate],
        "metadata": metadata,
    }


def _coerce_action_chunk(value: Any) -> list[list[float]]:
    if not isinstance(value, (list, tuple)):
        return []
    if value and all(isinstance(item, (int, float)) for item in value):
        return [[float(item) for item in value]]
    return [[float(item) for item in row] for row in value]


def _episode_summary(
    episode_id: str,
    task_id: str,
    success: bool,
    length: int,
    total_reward: float,
    failure_reason: str | None,
    decisions: list[dict[str, Any]],
) -> dict[str, Any]:
    selected = [decision["decision"]["selected_candidate"] for decision in decisions]
    fallback_count = sum(1 for decision in decisions if decision["decision"]["fallback"])
    latencies = [float(decision["decision_latency_ms"]) for decision in decisions]
    selected_candidates = [
        _selected_candidate(decision["decision"].get("candidates", [])) for decision in decisions
    ]
    return {
        "episode_id": episode_id,
        "task_id": task_id,
        "success": bool(success),
        "length": int(length),
        "total_reward": float(total_reward),
        "failure_reason": failure_reason,
        "fallback_count": fallback_count,
        "base_selected_count": sum(1 for candidate_id in selected if int(candidate_id) == 0),
        "avg_decision_latency_ms": _mean(latencies),
        "avg_predicted_success": _mean(
            [candidate.get("success_prob", 0.0) for candidate in selected_candidates]
        ),
        "avg_predicted_risk": _mean(
            [candidate.get("risk_prob", 0.0) for candidate in selected_candidates]
        ),
        "avg_predicted_lang_consistency": _mean(
            [candidate.get("lang_consistency_prob", 0.0) for candidate in selected_candidates]
        ),
        "avg_action_delta": _mean(
            [candidate.get("action_delta", 0.0) for candidate in selected_candidates]
        ),
    }


def _selected_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    for candidate in candidates:
        if candidate.get("selected"):
            return candidate
    return {}


def _write_summary_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "episode_id",
        "task_id",
        "success",
        "length",
        "total_reward",
        "failure_reason",
        "fallback_count",
        "base_selected_count",
        "avg_decision_latency_ms",
        "avg_predicted_success",
        "avg_predicted_risk",
        "avg_predicted_lang_consistency",
        "avg_action_delta",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _compute_metrics(
    summaries: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    mode: str,
) -> dict[str, Any]:
    num_episodes = len(summaries)
    total_steps = len(decisions)
    success_count = sum(1 for summary in summaries if summary["success"])
    failure_reasons = Counter(
        summary.get("failure_reason") or "unknown"
        for summary in summaries
        if not summary["success"]
    )
    selected_histogram = Counter(
        str(decision["decision"]["selected_candidate"]) for decision in decisions
    )
    selected_candidates = [
        _selected_candidate(decision["decision"].get("candidates", [])) for decision in decisions
    ]
    base_selected_rate = (
        sum(1 for decision in decisions if int(decision["decision"]["selected_candidate"]) == 0)
        / total_steps
        if total_steps
        else 0.0
    )
    first_metadata = decisions[0]["decision"] if decisions else {}
    return {
        "mode": mode,
        "num_episodes": num_episodes,
        "num_transitions": total_steps,
        "success_rate": success_count / num_episodes if num_episodes else 0.0,
        "avg_episode_length": _mean([summary["length"] for summary in summaries]),
        "num_failures": num_episodes - success_count,
        "failure_reasons": dict(sorted(failure_reasons.items())),
        "fallback_rate": (
            sum(1 for decision in decisions if decision["decision"]["fallback"]) / total_steps
            if total_steps
            else 0.0
        ),
        "avg_filtered_candidate_count": _mean(
            [decision["decision"]["filtered_candidate_count"] for decision in decisions]
        ),
        "base_selected_rate": base_selected_rate,
        "non_base_selected_rate": 1.0 - base_selected_rate if total_steps else 0.0,
        "selected_candidate_histogram": dict(sorted(selected_histogram.items())),
        "avg_decision_latency_ms": _mean(
            [decision["decision_latency_ms"] for decision in decisions]
        ),
        "avg_predicted_success": _mean(
            [candidate.get("success_prob", 0.0) for candidate in selected_candidates]
        ),
        "avg_predicted_risk": _mean(
            [candidate.get("risk_prob", 0.0) for candidate in selected_candidates]
        ),
        "avg_predicted_lang_consistency": _mean(
            [candidate.get("lang_consistency_prob", 0.0) for candidate in selected_candidates]
        ),
        "avg_action_delta": _mean(
            [candidate.get("action_delta", 0.0) for candidate in selected_candidates]
        ),
        "base_switch_margin": first_metadata.get("base_switch_margin"),
        "max_action_delta": first_metadata.get("max_action_delta"),
        "deviation_weight": first_metadata.get("deviation_weight"),
    }


def _mean(values: list[Any]) -> float:
    floats = [float(value) for value in values]
    return sum(floats) / len(floats) if floats else 0.0


if __name__ == "__main__":
    main()
