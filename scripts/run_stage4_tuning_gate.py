#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.visualization.safesteer_report import (  # noqa: E402
    load_safesteer_eval,
    write_safesteer_report,
)


SUMMARY_FIELDS = (
    "run_name",
    "mode",
    "noise_std",
    "risk_threshold",
    "risk_weight",
    "base_switch_margin",
    "max_action_delta",
    "deviation_weight",
    "success_rate",
    "num_episodes",
    "num_transitions",
    "avg_episode_length",
    "fallback_rate",
    "base_selected_rate",
    "non_base_selected_rate",
    "avg_filtered_candidate_count",
    "avg_action_delta",
    "avg_predicted_success",
    "avg_predicted_risk",
    "failure_reasons",
    "report_path",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Stage 4 SafeSteer tuning gate.")
    parser.add_argument(
        "--config",
        default="configs/experiment/stage4_eval_safesteer_libero_openvla.yaml",
        help="Base Stage 4 eval config.",
    )
    parser.add_argument(
        "--output-root",
        default="outputs/stage4_tuning_gate",
        help="Directory where all tuning runs and summaries are written.",
    )
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=11)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    summaries = []
    for spec in build_tuning_run_specs(
        output_root=output_root,
        num_episodes=int(args.num_episodes),
        seed=int(args.seed),
    ):
        print(f"Running Stage 4 tuning gate: {spec['run_name']}", flush=True)
        _run_eval_subprocess(config_path=Path(args.config), overrides=spec["overrides"])
        run_dir = Path(spec["output_dir"])
        report_path = run_dir / "safesteer_report.html"
        write_safesteer_report(load_safesteer_eval(run_dir), report_path)
        summaries.append(summarize_run(spec, run_dir, report_path))

    write_tuning_summary(summaries, output_root)
    print(f"Wrote tuning summary: {output_root / 'tuning_summary.json'}", flush=True)
    print(f"Wrote tuning summary: {output_root / 'tuning_summary.md'}", flush=True)


def build_tuning_run_specs(
    output_root: str | Path,
    num_episodes: int = 10,
    seed: int = 11,
) -> list[dict[str, Any]]:
    root = Path(output_root)
    runs = [
        {
            "run_name": "base",
            "mode": "base",
            "noise_std": None,
            "risk_threshold": None,
            "risk_weight": None,
            "base_switch_margin": None,
            "max_action_delta": None,
            "deviation_weight": None,
        },
        {
            "run_name": "A_default",
            "mode": "safesteer",
            "noise_std": 0.35,
            "risk_threshold": 0.65,
            "risk_weight": 1.0,
            "base_switch_margin": 0.0,
            "max_action_delta": None,
            "deviation_weight": 0.0,
        },
        {
            "run_name": "B_low_noise",
            "mode": "safesteer",
            "noise_std": 0.15,
            "risk_threshold": 0.65,
            "risk_weight": 1.0,
            "base_switch_margin": 0.0,
            "max_action_delta": None,
            "deviation_weight": 0.0,
        },
        {
            "run_name": "C_strict_filter",
            "mode": "safesteer",
            "noise_std": 0.15,
            "risk_threshold": 0.4,
            "risk_weight": 1.0,
            "base_switch_margin": 0.0,
            "max_action_delta": None,
            "deviation_weight": 0.0,
        },
        {
            "run_name": "D_risk_weighted",
            "mode": "safesteer",
            "noise_std": 0.15,
            "risk_threshold": 0.4,
            "risk_weight": 2.0,
            "base_switch_margin": 0.0,
            "max_action_delta": None,
            "deviation_weight": 0.0,
        },
        {
            "run_name": "E_conservative_margin",
            "mode": "safesteer",
            "noise_std": 0.15,
            "risk_threshold": 0.65,
            "risk_weight": 1.0,
            "base_switch_margin": 0.05,
            "max_action_delta": None,
            "deviation_weight": 0.0,
        },
        {
            "run_name": "F_delta_filter_0.20",
            "mode": "safesteer",
            "noise_std": 0.15,
            "risk_threshold": 0.65,
            "risk_weight": 1.0,
            "base_switch_margin": 0.05,
            "max_action_delta": 0.20,
            "deviation_weight": 0.0,
        },
        {
            "run_name": "G_delta_filter_0.15",
            "mode": "safesteer",
            "noise_std": 0.15,
            "risk_threshold": 0.65,
            "risk_weight": 1.0,
            "base_switch_margin": 0.05,
            "max_action_delta": 0.15,
            "deviation_weight": 0.0,
        },
        {
            "run_name": "H_deviation_penalty",
            "mode": "safesteer",
            "noise_std": 0.15,
            "risk_threshold": 0.65,
            "risk_weight": 1.0,
            "base_switch_margin": 0.05,
            "max_action_delta": 0.20,
            "deviation_weight": 1.0,
        },
    ]
    specs = []
    for run in runs:
        run_dir = root / str(run["run_name"])
        overrides = [
            f"run.name=stage4_tuning_gate_{run['run_name']}",
            f"run.output_dir={run_dir}",
            f"run.seed={int(seed)}",
            "run.overwrite=true",
            f"eval.mode={run['mode']}",
            f"eval.num_episodes={int(num_episodes)}",
            "env.suite=libero_spatial",
            "env.task_ids=[0]",
        ]
        if run["mode"] == "safesteer":
            overrides.extend(
                [
                    f"sampler.noise_std={run['noise_std']}",
                    f"risk_filter.risk_threshold={run['risk_threshold']}",
                    f"risk_filter.max_action_delta={_override_optional(run['max_action_delta'])}",
                    f"reranker.risk_weight={run['risk_weight']}",
                    f"reranker.base_switch_margin={run['base_switch_margin']}",
                    f"reranker.deviation_weight={run['deviation_weight']}",
                ]
            )
        spec = dict(run)
        spec["output_dir"] = str(run_dir)
        spec["overrides"] = overrides
        specs.append(spec)
    return specs


def summarize_run(
    spec: dict[str, Any],
    run_dir: str | Path,
    report_path: str | Path,
) -> dict[str, Any]:
    metrics_path = Path(run_dir) / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "run_name": spec["run_name"],
        "mode": spec["mode"],
        "noise_std": spec["noise_std"],
        "risk_threshold": spec["risk_threshold"],
        "risk_weight": spec["risk_weight"],
        "base_switch_margin": spec["base_switch_margin"],
        "max_action_delta": spec["max_action_delta"],
        "deviation_weight": spec["deviation_weight"],
        "success_rate": float(metrics.get("success_rate", 0.0)),
        "num_episodes": int(metrics.get("num_episodes", 0)),
        "num_transitions": int(metrics.get("num_transitions", 0)),
        "avg_episode_length": float(metrics.get("avg_episode_length", 0.0)),
        "fallback_rate": float(metrics.get("fallback_rate", 0.0)),
        "base_selected_rate": float(metrics.get("base_selected_rate", 0.0)),
        "non_base_selected_rate": float(metrics.get("non_base_selected_rate", 0.0)),
        "avg_filtered_candidate_count": float(
            metrics.get("avg_filtered_candidate_count", 0.0)
        ),
        "avg_action_delta": float(metrics.get("avg_action_delta", 0.0)),
        "avg_predicted_success": float(metrics.get("avg_predicted_success", 0.0)),
        "avg_predicted_risk": float(metrics.get("avg_predicted_risk", 0.0)),
        "failure_reasons": dict(metrics.get("failure_reasons", {})),
        "report_path": str(report_path),
    }


def write_tuning_summary(summaries: list[dict[str, Any]], output_root: str | Path) -> None:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "tuning_summary.json").write_text(
        json.dumps(summaries, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (root / "tuning_summary.md").write_text(
        _format_tuning_summary_markdown(summaries),
        encoding="utf-8",
    )


def _run_eval_subprocess(config_path: Path, overrides: list[str]) -> None:
    command = [
        sys.executable,
        "scripts/eval_safesteer.py",
        "--config",
        str(config_path),
    ]
    for override in overrides:
        command.extend(["--override", override])
    subprocess.run(command, cwd=ROOT, check=True)


def _format_tuning_summary_markdown(summaries: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage 4 Tuning Gate Summary",
        "",
        "| Run | Mode | Noise | Threshold | Risk Wt | Margin | Max Delta | Dev Wt | Success | Fallback | Base Selected | Avg Delta | Avg Risk | Failures | Report |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in summaries:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["run_name"]),
                    str(row["mode"]),
                    _fmt_optional(row["noise_std"]),
                    _fmt_optional(row["risk_threshold"]),
                    _fmt_optional(row["risk_weight"]),
                    _fmt_optional(row["base_switch_margin"]),
                    _fmt_optional(row["max_action_delta"]),
                    _fmt_optional(row["deviation_weight"]),
                    _fmt_rate(row["success_rate"]),
                    _fmt_rate(row["fallback_rate"]),
                    _fmt_rate(row["base_selected_rate"]),
                    f"{float(row['avg_action_delta']):.3f}",
                    f"{float(row['avg_predicted_risk']):.3f}",
                    json.dumps(row["failure_reasons"], sort_keys=True),
                    f"[html]({row['report_path']})",
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def _fmt_optional(value: Any) -> str:
    if value is None:
        return ""
    return f"{float(value):.3f}".rstrip("0").rstrip(".")


def _override_optional(value: Any) -> str:
    if value is None:
        return "null"
    return str(value)


def _fmt_rate(value: Any) -> str:
    return f"{100.0 * float(value):.1f}%"


if __name__ == "__main__":
    main()
