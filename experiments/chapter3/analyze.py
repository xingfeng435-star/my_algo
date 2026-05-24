from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.chapter3.analysis import build_chapter3_summary, load_records, render_text_summary, write_summary_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chapter 3 baseline and ARC statistical analysis.")
    parser.add_argument("records", type=Path, help="Episode records in JSON or JSONL format.")
    parser.add_argument(
        "--benchmark",
        default="unity_search",
        help="Benchmark label, e.g. unity_search or mujoco_continuous_control.",
    )
    parser.add_argument("--reference-algorithm", default="zero_shot_source", help="Baseline for relative gains.")
    parser.add_argument("--proposed-algorithm", default="arc", help="Algorithm treated as ARC/proposed method.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON summary output path.")
    parser.add_argument("--text-out", type=Path, default=None, help="Optional text summary output path.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    records = load_records(args.records)
    summary = build_chapter3_summary(
        records,
        benchmark=args.benchmark,
        reference_algorithm=args.reference_algorithm,
        proposed_algorithm=args.proposed_algorithm,
    )
    write_summary_outputs(summary, json_path=args.json_out, text_path=args.text_out)
    for line in render_text_summary(summary):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
