from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseVLAPolicy(ABC):
    """Interface implemented by frozen VLA candidate generators."""

    @abstractmethod
    def reset(self, instruction: str) -> None:
        """Reset policy state for a new instruction or episode."""

    @abstractmethod
    def sample_actions(
        self,
        observation: dict[str, Any],
        instruction: str,
        num_samples: int,
        horizon: int,
        temperature: float = 1.0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return candidate action chunks and optional metadata."""

