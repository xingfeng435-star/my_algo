from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.chapter2.analysis import build_analysis_report, load_records, write_analysis_report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Chapter 2 method and ablation analysis summaries.")
    parser.add_argument("records", type=Path, help="JSON file containing episode records.")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path.")
    parser.add_argument("--method-field", default="method", help="Record field used to group methods.")
    return parser


def run(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    records = load_records(args.records)
    report = build_analysis_report(records, method_field=args.method_field)
    output = args.output or args.records.with_name(f"{args.records.stem}_chapter2_analysis.json")
    write_analysis_report(report, output)
    print(f"chapter2 analysis -> {output}")
    for conclusion in report["conclusions"]:
        print(f"- {conclusion}")
    return 0


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
