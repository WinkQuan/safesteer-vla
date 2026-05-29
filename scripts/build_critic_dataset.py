#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.data.dataset import write_processed_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build critic parquet datasets from raw rollouts.")
    parser.add_argument("--raw-root", required=True, help="Raw rollout suite directory.")
    parser.add_argument("--processed-dir", required=True, help="Output directory for parquet files.")
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = write_processed_dataset(
        raw_root=args.raw_root,
        processed_dir=args.processed_dir,
        train_fraction=args.train_fraction,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
