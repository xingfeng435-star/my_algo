from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.chapter4.analysis import build_chapter4_analysis, render_text_summary, write_analysis_outputs


def _load_json_records(path: Path) -> List[Dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [record for record in data if isinstance(record, dict)]
    if isinstance(data, dict):
        records = data.get("episodes", data.get("records", []))
        if isinstance(records, list):
            return [record for record in records if isinstance(record, dict)]
    raise ValueError(f"Could not find episode records in {path}")


def _load_jsonl_records(path: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if isinstance(record, dict):
            records.append(record)
    return records


def _load_csv_records(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def load_records(path: Path) -> List[Dict[str, object]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return _load_jsonl_records(path)
    if suffix == ".csv":
        return _load_csv_records(path)
    return _load_json_records(path)


def parse_parameter_counts(values: Optional[Sequence[str]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for value in values or ():
        key, separator, raw_count = value.partition("=")
        if not separator:
            raise ValueError(f"Parameter count must be formatted as algorithm=count, got {value!r}")
        counts[key.strip()] = int(raw_count)
    return counts


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze chapter-4 rule adaptation experiment records.")
    parser.add_argument("--records", type=Path, required=True, help="Episode records as JSON, JSONL, or CSV.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path for structured JSON output.")
    parser.add_argument("--text-out", type=Path, default=None, help="Optional path for text summary output.")
    parser.add_argument(
        "--parameter-count",
        action="append",
        default=[],
        help="Optional trainable parameter count, formatted as algorithm=count. May be repeated.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    records = load_records(args.records)
    payload = build_chapter4_analysis(records, parameter_counts=parse_parameter_counts(args.parameter_count))
    write_analysis_outputs(payload, json_path=args.json_out, text_path=args.text_out)
    if args.text_out is None:
        print(render_text_summary(payload), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
