from __future__ import annotations

from pathlib import Path
from typing import Any

from safesteer.critics.features import TabularCriticFeatureExtractor


LABEL_COLUMNS = {
    "success": "success_label",
    "risk": "risk_label",
    "lang_consistency": "lang_consistency_label",
}


class CriticParquetDataset:
    def __init__(
        self,
        path: str | Path,
        feature_extractor: TabularCriticFeatureExtractor,
    ) -> None:
        self.path = Path(path)
        self.feature_extractor = feature_extractor
        self.rows = _read_rows(self.path)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import torch

        row = self.rows[idx]
        return {
            "features": torch.tensor(
                self.feature_extractor.encode_row(row),
                dtype=torch.float32,
            ),
            "labels": {
                name: torch.tensor(float(bool(row[column])), dtype=torch.float32)
                for name, column in LABEL_COLUMNS.items()
            },
        }

    def label_counts(self) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for name, column in LABEL_COLUMNS.items():
            positives = sum(1 for row in self.rows if bool(row[column]))
            counts[name] = {
                "positive": positives,
                "negative": len(self.rows) - positives,
            }
        return counts


def _read_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise ImportError("pyarrow is required to read critic parquet datasets.") from exc
    return pq.read_table(path).to_pylist()
