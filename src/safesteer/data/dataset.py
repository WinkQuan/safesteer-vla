from __future__ import annotations

import json
import math
import pickle
import random
from collections import Counter
from pathlib import Path
from typing import Any

from safesteer.envs.risk_labelers import RISK_KEYS, compute_action_norm, normalize_risk_labels


CRITIC_FIELDS = (
    "episode_id",
    "task_id",
    "source",
    "t",
    "instruction",
    "success_label",
    "risk_label",
    "lang_consistency_label",
    "collision_risk",
    "wrong_object_risk",
    "target_push_away_risk",
    "out_of_workspace_risk",
    "drop_risk",
    "no_progress_risk",
    "irreversible_risk",
    "reward",
    "done",
    "task_progress",
    "task_progress_delta",
    "action_norm",
    "inference_latency_ms",
    "observation_json",
    "next_observation_json",
    "action_json",
    "action_chunk_json",
    "metadata_json",
)


def load_raw_episodes(raw_root: str | Path) -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    for path in sorted(Path(raw_root).rglob("episode_*.pkl")):
        with path.open("rb") as file:
            episode = pickle.load(file)
        if not isinstance(episode, dict):
            raise TypeError(f"Raw rollout must contain a dictionary: {path}")
        episode.setdefault("metadata", {})
        episode["metadata"].setdefault("raw_path", str(path))
        episodes.append(episode)
    return episodes


def flatten_critic_rows(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode in episodes:
        episode_id = str(episode["episode_id"])
        task_id = str(episode["task_id"])
        instruction = str(episode["instruction"])
        episode_metadata = dict(episode.get("metadata", {}))
        source = str(episode_metadata.get("source", "unknown"))
        success_label = bool(episode.get("success", False))
        previous_progress = 0.0

        for transition in episode.get("transitions", []):
            metadata = dict(transition.get("metadata", {}))
            previous_progress = float(metadata.get("previous_task_progress", previous_progress))
            task_progress = float(transition.get("task_progress", 0.0))
            task_progress_delta = task_progress - previous_progress
            risk_labels = normalize_risk_labels(transition.get("risk_labels"))
            risk_label = bool(transition.get("risk_label", any(risk_labels.values())))
            lang_consistency_label = (
                task_progress_delta > 0.0
                and not risk_labels["wrong_object_risk"]
                and not risk_labels["out_of_workspace_risk"]
                and not risk_labels["target_push_away_risk"]
            )

            row = {
                "episode_id": episode_id,
                "task_id": task_id,
                "source": str(metadata.get("source", source)),
                "t": int(transition.get("t", 0)),
                "instruction": instruction,
                "success_label": success_label,
                "risk_label": risk_label,
                "lang_consistency_label": lang_consistency_label,
                "reward": float(transition.get("reward", 0.0)),
                "done": bool(transition.get("done", False)),
                "task_progress": task_progress,
                "task_progress_delta": task_progress_delta,
                "action_norm": compute_action_norm(transition.get("action")),
                "inference_latency_ms": float(metadata.get("inference_latency_ms", 0.0)),
                "observation_json": _json_dumps(transition.get("observation", {})),
                "next_observation_json": _json_dumps(transition.get("next_observation", {})),
                "action_json": _json_dumps(transition.get("action")),
                "action_chunk_json": _json_dumps(transition.get("action_chunk")),
                "metadata_json": _json_dumps(metadata),
            }
            for key in RISK_KEYS:
                row[key] = bool(risk_labels[key])
            rows.append(_ordered_row(row))
            previous_progress = task_progress
    return rows


def split_rows_by_episode(
    rows: list[dict[str, Any]], train_fraction: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    episode_keys = sorted({(row["source"], row["episode_id"]) for row in rows})
    rng = random.Random(seed)
    rng.shuffle(episode_keys)
    if len(episode_keys) <= 1:
        train_keys = set(episode_keys)
    else:
        train_count = int(math.floor(len(episode_keys) * train_fraction))
        train_count = max(1, min(len(episode_keys) - 1, train_count))
        train_keys = set(episode_keys[:train_count])

    train_rows = [row for row in rows if (row["source"], row["episode_id"]) in train_keys]
    val_rows = [row for row in rows if (row["source"], row["episode_id"]) not in train_keys]
    return train_rows, val_rows


def write_processed_dataset(
    raw_root: str | Path,
    processed_dir: str | Path,
    train_fraction: float,
    seed: int,
) -> dict[str, Any]:
    episodes = load_raw_episodes(raw_root)
    rows = flatten_critic_rows(episodes)
    train_rows, val_rows = split_rows_by_episode(rows, train_fraction=train_fraction, seed=seed)

    processed_path = Path(processed_dir)
    processed_path.mkdir(parents=True, exist_ok=True)
    train_path = processed_path / "critic_train.parquet"
    val_path = processed_path / "critic_val.parquet"
    write_parquet(train_rows, train_path)
    write_parquet(val_rows, val_path)

    manifest = {
        "raw_root": str(raw_root),
        "processed_dir": str(processed_path),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "num_episodes": len(episodes),
        "num_rows": len(rows),
        "num_train_rows": len(train_rows),
        "num_val_rows": len(val_rows),
        "train_fraction": float(train_fraction),
        "seed": int(seed),
        "fields": list(CRITIC_FIELDS),
        "source_counts": dict(Counter(row["source"] for row in rows)),
    }
    manifest_path = processed_path / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def write_parquet(rows: list[dict[str, Any]], path: str | Path) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise ImportError(
            "pyarrow>=15 is required to write stage-2 parquet datasets. "
            "Install project requirements before running collect_rollouts.py."
        ) from exc

    table = pa.Table.from_pylist(rows, schema=_pyarrow_schema(pa))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _pyarrow_schema(pa: Any) -> Any:
    bool_fields = {
        "success_label",
        "risk_label",
        "lang_consistency_label",
        "collision_risk",
        "wrong_object_risk",
        "target_push_away_risk",
        "out_of_workspace_risk",
        "drop_risk",
        "no_progress_risk",
        "irreversible_risk",
        "done",
    }
    int_fields = {"t"}
    float_fields = {
        "reward",
        "task_progress",
        "task_progress_delta",
        "action_norm",
        "inference_latency_ms",
    }
    fields = []
    for field in CRITIC_FIELDS:
        if field in bool_fields:
            fields.append(pa.field(field, pa.bool_()))
        elif field in int_fields:
            fields.append(pa.field(field, pa.int64()))
        elif field in float_fields:
            fields.append(pa.field(field, pa.float64()))
        else:
            fields.append(pa.field(field, pa.string()))
    return pa.schema(fields)


def _ordered_row(row: dict[str, Any]) -> dict[str, Any]:
    return {field: row[field] for field in CRITIC_FIELDS}


def _json_dumps(value: Any) -> str:
    return json.dumps(to_json_safe(value), sort_keys=True, separators=(",", ":"), default=str)


def to_json_safe(value: Any, *, drop_private: bool = True) -> Any:
    """Convert rollout payloads to compact JSON-safe Python values."""

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return {"type": "bytes", "length": len(value)}
    if _is_numpy_array(value):
        return _numpy_array_summary(value)
    if _is_numpy_scalar(value):
        return value.item()
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            key_str = str(key)
            if drop_private and key_str.startswith("_"):
                continue
            result[key_str] = to_json_safe(item, drop_private=drop_private)
        return result
    if isinstance(value, (list, tuple)):
        return [to_json_safe(item, drop_private=drop_private) for item in value]
    return str(value)


def _is_numpy_array(value: Any) -> bool:
    return value.__class__.__module__ == "numpy" and value.__class__.__name__ == "ndarray"


def _is_numpy_scalar(value: Any) -> bool:
    return value.__class__.__module__ == "numpy" and hasattr(value, "item")


def _numpy_array_summary(value: Any) -> dict[str, Any]:
    if getattr(value, "ndim", 0) == 0:
        return value.item()
    if getattr(value, "size", 0) <= 32:
        return value.tolist()
    return {
        "type": "ndarray",
        "shape": [int(dim) for dim in value.shape],
        "dtype": str(value.dtype),
    }
