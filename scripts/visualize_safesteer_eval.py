#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from safesteer.visualization.safesteer_report import (  # noqa: E402
    load_safesteer_eval,
    write_safesteer_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a static SafeSteer eval HTML report.")
    parser.add_argument(
        "--eval-dir",
        default="outputs/stage4_safesteer_libero_openvla",
        help="Directory containing metrics.json, episode_summary.csv, and decisions.jsonl.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="HTML output path. Defaults to <eval-dir>/safesteer_report.html.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eval_dir = Path(args.eval_dir)
    output = Path(args.output) if args.output else eval_dir / "safesteer_report.html"
    data = load_safesteer_eval(eval_dir)
    path = write_safesteer_report(data, output)
    print(f"Wrote SafeSteer report: {path}")


if __name__ == "__main__":
    main()
