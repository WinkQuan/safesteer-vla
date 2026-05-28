from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def elapsed_ms() -> Iterator[dict[str, float]]:
    state = {"elapsed_ms": 0.0}
    start = time.perf_counter()
    try:
        yield state
    finally:
        state["elapsed_ms"] = (time.perf_counter() - start) * 1000.0

