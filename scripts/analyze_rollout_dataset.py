from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.data.analysis import analyze_rollout_dataset, write_dataset_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze raw rollout and critic dataset quality.")
    parser.add_argument("--raw-root", required=True, help="Raw rollout root containing episode pkl files.")
    parser.add_argument("--processed-dir", default=None, help="Processed parquet dataset directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.processed_dir or args.raw_root
    report = analyze_rollout_dataset(
        raw_root=args.raw_root,
        processed_dir=args.processed_dir,
    )
    paths = write_dataset_report(report, output_dir)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Wrote dataset report JSON: {paths['json']}")
    print(f"Wrote dataset report Markdown: {paths['markdown']}")


if __name__ == "__main__":
    main()
