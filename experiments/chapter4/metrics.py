from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from experiments.chapter4.rcpa import RULE_R0, RULE_R1, RULE_R2

try:  # Reuse shared metric primitives when available.
    from ugv_experiments.metrics import (  # type: ignore
        EpisodeRecord,
        MetricValue,
        write_json,
    )
except ImportError:  # Fallback for standalone chapter-4 analysis use.
    EpisodeRecord = Any  # type: ignore

    @dataclass(frozen=True)
    class MetricValue:  # type: ignore
        name: str
        value: float
        count: int
        numerator: Optional[float] = None
        denominator: Optional[float] = None

        def as_dict(self) -> Dict[str, object]:
            return {
                "name": self.name,
                "value": self.value,
                "count": self.count,
                "numerator": self.numerator,
                "denominator": self.denominator,
            }

    def write_json(path: str, payload: Mapping[str, object]) -> None:  # type: ignore
        import json

        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)


RULE_LABELS = {
    RULE_R0: "R0",
    RULE_R1: "R1",
    RULE_R2: "R2",
}

SUCCESS_FIELDS = ("success", "is_success", "episode_success", "task_success", "reached_goal")
RULE_OBEDIENCE_FIELDS = ("rule_obeyed", "rule_satisfied", "obeyed_rule", "constraint_satisfied")
VIOLATION_FIELDS = ("violation", "violated", "rule_violation", "rule_violated", "unsafe", "hit_forbidden_region")
VIOLATION_COUNT_FIELDS = ("violation_count", "rule_violation_count", "num_violations", "forbidden_region_entries")
RULE_OCCUPIED_FIELDS = ("rule_occupied_steps", "rule_occupancy_steps", "rule_area_steps", "occupied_rule_steps")
RULE_STEP_FIELDS = ("rule_steps", "episode_steps", "steps", "total_steps")
RULE_OCCUPIED_BOOL_FIELDS = ("in_rule_region", "rule_occupied", "entered_rule_region")
TPR_FIELDS = ("TPR", "tpr", "trainable_parameter_ratio", "trainable_params_ratio")
TRAINABLE_PARAM_FIELDS = ("trainable_params", "trainable_parameters", "theta_train")
TOTAL_PARAM_FIELDS = ("total_params", "total_parameters", "theta_total")
RULE_FIELDS = ("rule", "rule_id", "rule_name", "rule_condition", "condition")
ALGORITHM_FIELDS = ("algorithm", "algorithm_key", "baseline", "method", "policy")


def _metric_to_dict(metric: MetricValue) -> Dict[str, object]:
    if hasattr(metric, "as_dict"):
        return dict(metric.as_dict())  # type: ignore[no-any-return]
    if hasattr(metric, "__dict__"):
        return dict(metric.__dict__)
    return {"value": float(metric)}  # type: ignore[arg-type]


def _summarize_numeric(name: str, values: Iterable[float]) -> MetricValue:
    samples = [float(value) for value in values if value is not None]
    return MetricValue(name=name, value=sum(samples) / len(samples) if samples else 0.0, count=len(samples))


def _summarize_binary_rate(name: str, values: Iterable[bool]) -> MetricValue:
    samples = [bool(value) for value in values]
    numerator = float(sum(1 for value in samples if value))
    denominator = float(len(samples))
    return MetricValue(
        name=name,
        value=100.0 * numerator / denominator if denominator else 0.0,
        count=len(samples),
        unit="%",
        numerator=numerator,
        denominator=denominator,
    )


def _summarize_fraction_rate(name: str, components: Iterable[Tuple[float, float]]) -> MetricValue:
    numerator = 0.0
    denominator = 0.0
    count = 0
    for item_numerator, item_denominator in components:
        if item_denominator <= 0:
            continue
        numerator += float(item_numerator)
        denominator += float(item_denominator)
        count += 1
    return MetricValue(
        name=name,
        value=100.0 * numerator / denominator if denominator else 0.0,
        count=count,
        unit="%",
        numerator=numerator,
        denominator=denominator,
    )


def _read_field(record: EpisodeRecord, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if isinstance(record, Mapping) and name in record:
            return record[name]
        if hasattr(record, name):
            return getattr(record, name)
    if isinstance(record, Mapping):
        metrics = record.get("metrics")
        if isinstance(metrics, Mapping):
            for name in names:
                if name in metrics:
                    return metrics[name]
    extras = getattr(record, "extras", None)
    if isinstance(extras, Mapping):
        for name in names:
            if name in extras:
                return extras[name]
    return default


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "success", "succeeded", "passed"}
    return bool(value)


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def rule_label(record: EpisodeRecord) -> str:
    raw = _read_field(record, RULE_FIELDS, RULE_R0)
    if isinstance(raw, str):
        token = raw.strip().upper()
        if token in {"R0", "0", "RULE_R0"}:
            return "R0"
        if token in {"R1", "1", "RULE_R1"}:
            return "R1"
        if token in {"R2", "2", "RULE_R2"}:
            return "R2"
        return token
    return RULE_LABELS.get(int(raw), f"R{raw}")


def algorithm_label(record: EpisodeRecord) -> str:
    raw = _read_field(record, ALGORITHM_FIELDS, "unknown")
    return str(raw).strip() or "unknown"


def success(record: EpisodeRecord) -> bool:
    return _as_bool(_read_field(record, SUCCESS_FIELDS, False))


def violates_rule(record: EpisodeRecord) -> bool:
    count = _read_field(record, VIOLATION_COUNT_FIELDS, None)
    if count is not None:
        return _as_float(count) > 0.0
    return _as_bool(_read_field(record, VIOLATION_FIELDS, False))


def obeys_rule(record: EpisodeRecord) -> bool:
    explicit = _read_field(record, RULE_OBEDIENCE_FIELDS, None)
    if explicit is not None:
        return _as_bool(explicit)
    return not violates_rule(record)


def rule_occupancy_component(record: EpisodeRecord) -> Tuple[float, float]:
    occupied_steps = _read_field(record, RULE_OCCUPIED_FIELDS, None)
    total_steps = _read_field(record, RULE_STEP_FIELDS, None)
    if occupied_steps is not None and total_steps is not None:
        return _as_float(occupied_steps), _as_float(total_steps)

    occupied_flag = _read_field(record, RULE_OCCUPIED_BOOL_FIELDS, None)
    if occupied_flag is not None:
        return (1.0 if _as_bool(occupied_flag) else 0.0, 1.0)

    return (0.0, 0.0)


def trainable_parameter_ratio(record: EpisodeRecord) -> Optional[float]:
    explicit = _read_field(record, TPR_FIELDS, None)
    if explicit is not None:
        value = _as_float(explicit)
        return value * 100.0 if 0.0 <= value <= 1.0 else value

    trainable = _read_field(record, TRAINABLE_PARAM_FIELDS, None)
    total = _read_field(record, TOTAL_PARAM_FIELDS, None)
    if trainable is None or total is None:
        return None
    denominator = _as_float(total)
    if denominator <= 0.0:
        return None
    return 100.0 * _as_float(trainable) / denominator


def summarize_chapter4_records(records: Iterable[EpisodeRecord]) -> Dict[str, Dict[str, object]]:
    samples = list(records)
    return {
        "SR": _metric_to_dict(_summarize_binary_rate("SR", (success(record) for record in samples))),
        "ROR": _metric_to_dict(_summarize_fraction_rate("ROR", (rule_occupancy_component(record) for record in samples))),
        "VR": _metric_to_dict(_summarize_binary_rate("VR", (violates_rule(record) for record in samples))),
        "TPR": _metric_to_dict(
            _summarize_numeric(
                "TPR",
                (
                    value
                    for value in (trainable_parameter_ratio(record) for record in samples)
                    if value is not None
                ),
            )
        ),
    }


def group_by_rule(records: Iterable[EpisodeRecord]) -> Dict[str, List[EpisodeRecord]]:
    grouped: Dict[str, List[EpisodeRecord]] = {}
    for record in records:
        grouped.setdefault(rule_label(record), []).append(record)
    return {label: list(grouped.get(label, [])) for label in ("R0", "R1", "R2")}


def group_by_algorithm_and_rule(records: Iterable[EpisodeRecord]) -> Dict[str, Dict[str, List[EpisodeRecord]]]:
    grouped: Dict[str, Dict[str, List[EpisodeRecord]]] = {}
    for record in records:
        grouped.setdefault(algorithm_label(record), {}).setdefault(rule_label(record), []).append(record)
    for algorithm in grouped:
        for label in ("R0", "R1", "R2"):
            grouped[algorithm].setdefault(label, [])
    return grouped


def compute_chapter4_metrics(
    records: Iterable[EpisodeRecord],
    *,
    include_algorithm_groups: bool = True,
) -> Dict[str, object]:
    samples = list(records)
    by_rule = {
        label: summarize_chapter4_records(rule_records)
        for label, rule_records in group_by_rule(samples).items()
    }
    payload: Dict[str, object] = {
        "overall": summarize_chapter4_records(samples),
        "by_rule": by_rule,
    }
    if include_algorithm_groups:
        payload["by_algorithm_rule"] = {
            algorithm: {
                label: summarize_chapter4_records(rule_records)
                for label, rule_records in rule_groups.items()
            }
            for algorithm, rule_groups in group_by_algorithm_and_rule(samples).items()
        }
    return payload


def metric_value(metrics: Mapping[str, object], metric_name: str, default: float = 0.0) -> float:
    value = metrics.get(metric_name)
    if isinstance(value, Mapping):
        return _as_float(value.get("value"), default)
    return _as_float(value, default)
