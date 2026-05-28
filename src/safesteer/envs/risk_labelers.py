from __future__ import annotations

from typing import Any


RISK_KEYS = (
    "collision_risk",
    "wrong_object_risk",
    "target_push_away_risk",
    "out_of_workspace_risk",
    "drop_risk",
    "no_progress_risk",
    "irreversible_risk",
)


def normalize_risk_labels(raw_labels: dict[str, Any] | None) -> dict[str, bool]:
    """Return a complete boolean risk-label dictionary."""

    raw_labels = raw_labels or {}
    return {key: bool(raw_labels.get(key, False)) for key in RISK_KEYS}


def has_any_risk(raw_labels: dict[str, Any] | None) -> bool:
    return any(normalize_risk_labels(raw_labels).values())

