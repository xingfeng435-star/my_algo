from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from experiments.chapter2.baselines import ABLATION_METHODS, BASELINE_METHODS, get_method_spec, normalize_method_key
from experiments.chapter2.metrics import Chapter2Metrics, group_records, summarize_chapter2_metrics

try:
    from ugv_experiments.metrics import write_json as _common_write_json  # type: ignore
except Exception:  # pragma: no cover - fallback for standalone analysis use.
    _common_write_json = None


@dataclass(frozen=True)
class MethodSummary:
    key: str
    display_name: str
    family: str
    metrics: Chapter2Metrics

    def as_dict(self) -> Dict[str, object]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "family": self.family,
            "metrics": self.metrics.as_dict(),
        }


def summarize_methods(records: Iterable[object], method_field: str = "method") -> List[MethodSummary]:
    summaries: List[MethodSummary] = []
    for method, method_records in group_records(records, method_field).items():
        key = normalize_method_key(str(method))
        spec = get_method_spec(key)
        summaries.append(
            MethodSummary(
                key=spec.key,
                display_name=spec.display_name,
                family=spec.family,
                metrics=summarize_chapter2_metrics(method_records),
            )
        )
    return sorted(summaries, key=lambda item: (-item.metrics.wgsr, item.metrics.cr, item.key != "ppo_pgh_dr", item.display_name))


def method_comparison_summary(records: Iterable[object], method_field: str = "method") -> Dict[str, object]:
    summaries = summarize_methods(records, method_field=method_field)
    methods = [summary for summary in summaries if summary.key in BASELINE_METHODS]
    return {
        "type": "method_comparison",
        "methods": [summary.as_dict() for summary in methods],
        "best_by_wgsr": _best_key(methods),
    }


def ablation_summary(records: Iterable[object], method_field: str = "method") -> Dict[str, object]:
    summaries = summarize_methods(records, method_field=method_field)
    proposed = next((summary for summary in summaries if summary.key == "ppo_pgh_dr"), None)
    ablations = [summary for summary in summaries if summary.key in ABLATION_METHODS]
    return {
        "type": "ablation",
        "reference": proposed.as_dict() if proposed else None,
        "ablations": [
            {
                **summary.as_dict(),
                "delta_vs_pgh_dr": _metric_delta(proposed.metrics, summary.metrics) if proposed else None,
            }
            for summary in ablations
        ],
    }


def build_conclusions(method_summary: Mapping[str, object], ablations: Mapping[str, object]) -> List[str]:
    conclusions: List[str] = []
    methods = list(method_summary.get("methods", []))
    if methods:
        best = methods[0]
        conclusions.append(
            f"{best['display_name']} obtains the strongest weighted generalization success rate "
            f"({best['metrics']['WGSR']:.3f}) among the compared Chapter 2 methods."
        )

    ablation_rows = list(ablations.get("ablations", []))
    drops = [
        (row, row.get("delta_vs_pgh_dr"))
        for row in ablation_rows
        if isinstance(row.get("delta_vs_pgh_dr"), Mapping)
    ]
    if drops:
        largest_drop, delta = min(drops, key=lambda item: item[1]["WGSR"])
        conclusions.append(
            f"The largest ablation drop is {largest_drop['display_name']} "
            f"(WGSR delta {delta['WGSR']:.3f}), indicating that component is important for robustness."
        )

    if not conclusions:
        conclusions.append("No comparable Chapter 2 records were available for conclusions.")
    return conclusions


def build_analysis_report(records: Iterable[object], method_field: str = "method") -> Dict[str, object]:
    materialized = list(records)
    methods = method_comparison_summary(materialized, method_field=method_field)
    ablations = ablation_summary(materialized, method_field=method_field)
    return {
        "chapter": 2,
        "episode_count": len(materialized),
        "method_comparison": methods,
        "ablation": ablations,
        "conclusions": build_conclusions(methods, ablations),
    }


def write_analysis_report(report: Mapping[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if _common_write_json is not None:
        _common_write_json(path, report)  # type: ignore[misc]
        return
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


def load_records(path: Path) -> List[object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, Mapping) and isinstance(data.get("episodes"), list):
        return data["episodes"]  # type: ignore[return-value]
    raise ValueError(f"{path} must contain a JSON list or an object with an 'episodes' list")


def _best_key(summaries: Sequence[MethodSummary]) -> Optional[str]:
    if not summaries:
        return None
    return summaries[0].key


def _metric_delta(reference: Chapter2Metrics, candidate: Chapter2Metrics) -> Dict[str, float]:
    return {
        "SR": candidate.sr - reference.sr,
        "CR": candidate.cr - reference.cr,
        "WGSR": candidate.wgsr - reference.wgsr,
    }
