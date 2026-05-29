from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from safesteer.data.dataset import flatten_critic_rows, load_raw_episodes
from safesteer.envs.risk_labelers import RISK_KEYS


LABEL_FIELDS = ("success_label", "risk_label", "lang_consistency_label")


def analyze_rollout_dataset(
    raw_root: str | Path,
    processed_dir: str | Path | None = None,
) -> dict[str, Any]:
    episodes = load_raw_episodes(raw_root)
    rows = flatten_critic_rows(episodes)
    manifest = _load_manifest(processed_dir)

    report = {
        "raw_root": str(raw_root),
        "processed_dir": str(processed_dir) if processed_dir is not None else None,
        "num_episodes": len(episodes),
        "num_transitions": len(rows),
        "episode_source_counts": dict(
            sorted(Counter(_episode_source(episode) for episode in episodes).items())
        ),
        "transition_source_counts": dict(
            sorted(Counter(str(row["source"]) for row in rows).items())
        ),
        "task_counts": dict(
            sorted(Counter(str(episode.get("task_id", "unknown")) for episode in episodes).items())
        ),
        "success_rate": _positive_rate(
            bool(episode.get("success", False)) for episode in episodes
        ),
        "episode_length": _numeric_summary(
            [float(len(episode.get("transitions", []))) for episode in episodes]
        ),
        "failure_reasons": dict(
            sorted(
                Counter(
                    str(episode.get("failure_reason") or "unknown")
                    for episode in episodes
                    if not bool(episode.get("success", False))
                ).items()
            )
        ),
        "label_positive_rates": {
            field: _positive_rate(bool(row[field]) for row in rows) for field in LABEL_FIELDS
        },
        "risk_positive_rates": {
            field: _positive_rate(bool(row[field]) for row in rows) for field in RISK_KEYS
        },
        "action_norm": _numeric_summary([float(row["action_norm"]) for row in rows]),
        "inference_latency_ms": _numeric_summary(
            [float(row["inference_latency_ms"]) for row in rows]
        ),
        "processed": _processed_summary(manifest),
    }
    report["warnings"] = _build_warnings(report, rows, manifest)
    return report


def write_dataset_report(
    report: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    json_path = output_path / "dataset_report.json"
    markdown_path = output_path / "dataset_report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(format_dataset_report_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": markdown_path}


def format_dataset_report_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Rollout Dataset Report",
        "",
        "## Summary",
        "",
        f"- Raw root: `{report['raw_root']}`",
        f"- Processed dir: `{report.get('processed_dir') or ''}`",
        f"- Episodes: {report['num_episodes']}",
        f"- Transitions: {report['num_transitions']}",
        f"- Success rate: {_fmt_rate(report['success_rate'])}",
        f"- Episode length avg: {_fmt_number(report['episode_length']['avg'])}",
        "",
        "## Labels",
        "",
    ]
    for field, value in report["label_positive_rates"].items():
        lines.append(f"- {field}: {_fmt_rate(value)}")
    lines.extend(["", "## Risks", ""])
    for field, value in report["risk_positive_rates"].items():
        lines.append(f"- {field}: {_fmt_rate(value)}")
    lines.extend(
        [
            "",
            "## Numeric Summaries",
            "",
            f"- action_norm: {_fmt_summary(report['action_norm'])}",
            f"- inference_latency_ms: {_fmt_summary(report['inference_latency_ms'])}",
            "",
            "## Splits",
            "",
            f"- Train rows: {report['processed']['num_train_rows']}",
            f"- Val rows: {report['processed']['num_val_rows']}",
            "",
            "## Warnings",
            "",
        ]
    )
    if report["warnings"]:
        lines.extend(f"- {warning}" for warning in report["warnings"])
    else:
        lines.append("- none")
    lines.append("")
    return "\n".join(lines)


def _load_manifest(processed_dir: str | Path | None) -> dict[str, Any] | None:
    if processed_dir is None:
        return None
    manifest_path = Path(processed_dir) / "dataset_manifest.json"
    if not manifest_path.exists():
        return None
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _processed_summary(manifest: dict[str, Any] | None) -> dict[str, Any]:
    if manifest is None:
        return {
            "manifest_found": False,
            "num_train_rows": 0,
            "num_val_rows": 0,
            "num_rows": 0,
        }
    return {
        "manifest_found": True,
        "num_train_rows": int(manifest.get("num_train_rows", 0)),
        "num_val_rows": int(manifest.get("num_val_rows", 0)),
        "num_rows": int(manifest.get("num_rows", 0)),
        "train_path": manifest.get("train_path"),
        "val_path": manifest.get("val_path"),
    }


def _build_warnings(
    report: dict[str, Any],
    rows: list[dict[str, Any]],
    manifest: dict[str, Any] | None,
) -> list[str]:
    warnings: list[str] = []
    if report["num_episodes"] == 0:
        warnings.append("No raw episodes found.")
    if report["num_transitions"] == 0:
        warnings.append("No transitions found.")
    if manifest is None:
        warnings.append("Processed dataset manifest not found.")
    elif int(manifest.get("num_val_rows", 0)) == 0:
        warnings.append("Validation split has zero rows.")

    for field in LABEL_FIELDS:
        count = sum(1 for row in rows if bool(row[field]))
        if rows and count == 0:
            warnings.append(f"{field} has no positive examples.")
        elif rows and count == len(rows):
            warnings.append(f"{field} has no negative examples.")
    for field in RISK_KEYS:
        count = sum(1 for row in rows if bool(row[field]))
        if rows and count == 0:
            warnings.append(f"{field} has no positive examples.")
        elif rows and count == len(rows):
            warnings.append(f"{field} has no negative examples.")
    return warnings


def _episode_source(episode: dict[str, Any]) -> str:
    return str(episode.get("metadata", {}).get("source", "unknown"))


def _positive_rate(values: Any) -> float:
    items = [bool(value) for value in values]
    return sum(1 for value in items if value) / len(items) if items else 0.0


def _numeric_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"avg": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0, "min": 0.0}
    sorted_values = sorted(values)
    return {
        "min": sorted_values[0],
        "avg": sum(sorted_values) / len(sorted_values),
        "p50": _percentile(sorted_values, 0.5),
        "p90": _percentile(sorted_values, 0.9),
        "max": sorted_values[-1],
    }


def _percentile(sorted_values: list[float], percentile: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    index = percentile * (len(sorted_values) - 1)
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = index - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _fmt_rate(value: float) -> str:
    return f"{100.0 * float(value):.2f}%"


def _fmt_number(value: float) -> str:
    return f"{float(value):.3f}"


def _fmt_summary(summary: dict[str, float]) -> str:
    return (
        f"avg={_fmt_number(summary['avg'])}, "
        f"p50={_fmt_number(summary['p50'])}, "
        f"p90={_fmt_number(summary['p90'])}, "
        f"max={_fmt_number(summary['max'])}"
    )
