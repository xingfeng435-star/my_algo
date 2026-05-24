from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .metrics import MetricValue, write_json


@dataclass(frozen=True)
class MethodMetrics:
    method: str
    metrics: Mapping[str, MetricValue]
    tags: Sequence[str] = field(default_factory=tuple)

    def metric_value(self, name: str) -> float:
        metric = self.metrics.get(name)
        return float("nan") if metric is None else metric.value

    def as_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "tags": list(self.tags),
            "metrics": {name: metric.as_dict() for name, metric in self.metrics.items()},
        }


@dataclass(frozen=True)
class AnalysisReport:
    chapter: int
    title: str
    rows: Sequence[MethodMetrics]
    notes: Sequence[str] = field(default_factory=tuple)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "chapter": self.chapter,
            "title": self.title,
            "rows": [row.as_dict() for row in self.rows],
            "notes": list(self.notes),
        }

    def write_json(self, path: Path) -> None:
        write_json(path, self.as_dict())


def sort_methods(
    rows: Iterable[MethodMetrics],
    metric_name: str,
    *,
    descending: bool = True,
) -> List[MethodMetrics]:
    def key(row: MethodMetrics) -> float:
        value = row.metric_value(metric_name)
        if math.isnan(value):
            return -math.inf if descending else math.inf
        return value

    return sorted(rows, key=key, reverse=descending)


def best_method(rows: Iterable[MethodMetrics], metric_name: str, *, descending: bool = True) -> Optional[MethodMetrics]:
    sorted_rows = sort_methods(rows, metric_name, descending=descending)
    return sorted_rows[0] if sorted_rows else None


def metric_table(rows: Iterable[MethodMetrics]) -> List[Dict[str, Any]]:
    table: List[Dict[str, Any]] = []
    for row in rows:
        entry: Dict[str, Any] = {"method": row.method}
        for name, metric in row.metrics.items():
            entry[name] = metric.value
            entry[f"{name}_count"] = metric.count
        table.append(entry)
    return table


def comparison_note(
    challenger: MethodMetrics,
    baseline: MethodMetrics,
    metric_name: str,
    *,
    unit: str = "points",
) -> str:
    challenger_value = challenger.metric_value(metric_name)
    baseline_value = baseline.metric_value(metric_name)
    delta = challenger_value - baseline_value
    sign = "+" if delta >= 0 else ""
    return f"{challenger.method} vs {baseline.method} on {metric_name}: {sign}{delta:.2f} {unit}"


def write_report(path: Path, report: AnalysisReport) -> None:
    report.write_json(path)
