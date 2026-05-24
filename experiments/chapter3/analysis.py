from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

try:
    from ugv_experiments.metrics import write_json  # type: ignore
except ImportError:

    def write_json(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


from experiments.chapter3.baselines import baseline_registry_as_dict
from experiments.chapter3.metrics import (
    condition_key,
    pairwise_relative_improvement,
    perturbation_strength_key,
    recovery_rate_table,
    summarize_by_algorithm,
    summarize_by_dynamics_condition,
    summarize_by_shift_strength,
)


def build_chapter3_summary(
    records: Iterable[Any],
    *,
    benchmark: str = "unity_search",
    reference_algorithm: str = "zero_shot_source",
    proposed_algorithm: str = "arc",
) -> Dict[str, Any]:
    data = list(records)
    return {
        "chapter": 3,
        "benchmark": benchmark,
        "num_episodes": len(data),
        "baselines": baseline_registry_as_dict(),
        "overall": summarize_by_algorithm(data),
        "by_dynamics_condition": summarize_by_dynamics_condition(data),
        "by_shift_strength": summarize_by_shift_strength(data),
        "relative_improvement_percent": {
            "return": pairwise_relative_improvement(
                data,
                target_algorithm=proposed_algorithm,
                reference_algorithm=reference_algorithm,
                metric_name="return",
            ),
            "sr": pairwise_relative_improvement(
                data,
                target_algorithm=proposed_algorithm,
                reference_algorithm=reference_algorithm,
                metric_name="sr",
            ),
            "return_by_condition": pairwise_relative_improvement(
                data,
                target_algorithm=proposed_algorithm,
                reference_algorithm=reference_algorithm,
                metric_name="return",
                group_key=condition_key,
            ),
            "return_by_shift_strength": pairwise_relative_improvement(
                data,
                target_algorithm=proposed_algorithm,
                reference_algorithm=reference_algorithm,
                metric_name="return",
                group_key=perturbation_strength_key,
            ),
        },
        "performance_recovery_rate": recovery_rate_table(
            data,
            source_algorithm="source_domain",
            zero_shot_algorithm=reference_algorithm,
            metric_name="return",
            group_key=condition_key,
        ),
    }


def build_unity_search_summary(
    records: Iterable[Any],
    *,
    reference_algorithm: str = "zero_shot_source",
    proposed_algorithm: str = "arc",
) -> Dict[str, Any]:
    return build_chapter3_summary(
        records,
        benchmark="unity_search",
        reference_algorithm=reference_algorithm,
        proposed_algorithm=proposed_algorithm,
    )


def build_continuous_control_summary(
    records: Iterable[Any],
    *,
    benchmark: str = "mujoco_continuous_control",
    reference_algorithm: str = "zero_shot_source",
    proposed_algorithm: str = "arc",
) -> Dict[str, Any]:
    return build_chapter3_summary(
        records,
        benchmark=benchmark,
        reference_algorithm=reference_algorithm,
        proposed_algorithm=proposed_algorithm,
    )


def load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object on line {line_number} of {path}")
            records.append(value)
    return records


def load_json_records(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [dict(record) for record in payload]
    if isinstance(payload, dict) and isinstance(payload.get("episodes"), list):
        return [dict(record) for record in payload["episodes"]]
    raise ValueError(f"Expected a JSON list or an object with an 'episodes' list: {path}")


def load_records(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return load_jsonl_records(path)
    return load_json_records(path)


def write_text_summary(summary: Mapping[str, Any], path: Path) -> None:
    lines = render_text_summary(summary)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_text_summary(summary: Mapping[str, Any]) -> List[str]:
    lines = [
        f"Chapter {summary.get('chapter', 3)} analysis",
        f"Benchmark: {summary.get('benchmark', 'unknown')}",
        f"Episodes: {summary.get('num_episodes', 0)}",
        "",
        "Overall:",
    ]
    overall = summary.get("overall", {})
    if isinstance(overall, Mapping):
        for algorithm, metrics in sorted(overall.items()):
            if not isinstance(metrics, Mapping):
                continue
            ret = _metric_value(metrics, "return")
            sr = _metric_value(metrics, "sr")
            cr = _metric_value(metrics, "cr")
            lines.append(f"- {algorithm}: return={ret:.3f}, SR={sr:.3f}, CR={cr:.3f}")

    improvements = summary.get("relative_improvement_percent", {})
    if isinstance(improvements, Mapping):
        lines.extend(["", "Relative improvement (%):"])
        for metric_name, values in sorted(improvements.items()):
            if not isinstance(values, Mapping):
                continue
            rendered = ", ".join(f"{group}={float(value):.2f}" for group, value in sorted(values.items()))
            lines.append(f"- {metric_name}: {rendered}")
    return lines


def _metric_value(metrics: Mapping[str, Any], name: str) -> float:
    metric = metrics.get(name, {})
    if isinstance(metric, Mapping):
        return float(metric.get("value", 0.0))
    return float(metric)


def write_summary_outputs(
    summary: Mapping[str, Any],
    *,
    json_path: Optional[Path] = None,
    text_path: Optional[Path] = None,
) -> None:
    if json_path is not None:
        write_json(json_path, summary)
    if text_path is not None:
        write_text_summary(summary, text_path)
