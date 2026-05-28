from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseManipulationEnv(ABC):
    """Common interface for language-conditioned manipulation environments."""

    @abstractmethod
    def reset(self, task_id: str | None = None) -> dict[str, Any]:
        """Reset the environment and return an observation."""

    @abstractmethod
    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Step with one low-level action."""

    @abstractmethod
    def get_task_instruction(self) -> str:
        """Return the natural-language instruction for the active task."""

    @abstractmethod
    def compute_task_progress(self) -> float:
        """Return normalized task progress when available."""

    @abstractmethod
    def get_risk_info(self) -> dict[str, Any]:
        """Return latest simulator-derived risk labels and diagnostics."""

