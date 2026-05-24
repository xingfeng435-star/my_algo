from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    from ugv_experiments.metrics import (  # type: ignore
        EpisodeRecord,
        MetricValue,
        group_records as _common_group_records,
        relative_change as _common_relative_change,
        summarize_binary_rate as _common_summarize_binary_rate,
        summarize_numeric as _common_summarize_numeric,
    )
    _HAS_COMMON_METRICS = True
except ImportError:
    _HAS_COMMON_METRICS = False

    @dataclass(frozen=True)
    class EpisodeRecord:  # type: ignore[no-redef]
        episode_id: str
        algorithm: str
        reward: float
        success: bool = False
        collision: bool = False
        condition: str = "default"
        metadata: Mapping[str, Any] = None

    @dataclass(frozen=True)
    class MetricValue:  # type: ignore[no-redef]
        name: str
        value: float
        count: int = 0
        unit: str = ""

        def as_dict(self) -> Dict[str, Any]:
            return {"name": self.name, "value": self.value, "count": self.count, "unit": self.unit}

    def _common_summarize_numeric(values: Iterable[float], *, name: str = "value", unit: str = "") -> MetricValue:
        data = [float(value) for value in values]
        mean = sum(data) / len(data) if data else math.nan
        return MetricValue(name=name, value=mean, count=len(data), unit=unit)

    def _common_summarize_binary_rate(values: Iterable[Any], *, name: str = "rate", unit: str = "rate") -> MetricValue:
        data = [1.0 if bool(value) else 0.0 for value in values]
        mean = sum(data) / len(data) if data else math.nan
        return MetricValue(name=name, value=100.0 * mean, count=len(data), unit="%")

    def _common_group_records(records: Iterable[Any], key: Callable[[Any], Any]) -> Dict[Any, List[Any]]:
        groups: Dict[Any, List[Any]] = {}
        for record in records:
            groups.setdefault(key(record), []).append(record)
        return groups

    def _common_relative_change(value: float, reference: float) -> float:
        if reference == 0:
            return math.nan
        return (float(value) - float(reference)) / abs(float(reference))


Record = Any
RecordKey = Callable[[Record], Any]


def _get(record: Record, *names: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        for name in names:
            if name in record:
                return record[name]
        metadata = record.get("metadata")
        if isinstance(metadata, Mapping):
            for name in names:
                if name in metadata:
                    return metadata[name]
        return default

    for name in names:
        if hasattr(record, name):
            return getattr(record, name)
    metadata = getattr(record, "metadata", None)
    if isinstance(metadata, Mapping):
        for name in names:
            if name in metadata:
                return metadata[name]
    extras = getattr(record, "extras", None)
    if isinstance(extras, Mapping):
        for name in names:
            if name in extras:
                return extras[name]
    return default


def _metric_to_dict(metric: Any) -> Dict[str, Any]:
    if hasattr(metric, "as_dict"):
        return metric.as_dict()
    if hasattr(metric, "__dict__"):
        return dict(metric.__dict__)
    return {"value": metric}


def algorithm_key(record: Record) -> str:
    return str(_get(record, "algorithm", "baseline", "method", default="unknown"))


def condition_key(record: Record) -> str:
    return str(_get(record, "condition", "dynamics_condition", "benchmark", default="default"))


def dynamics_shift_key(record: Record) -> str:
    return str(_get(record, "dynamics_shift_id", "shift_id", "condition", default="default"))


def perturbation_strength_key(record: Record) -> str:
    value = _get(record, "perturbation_strength", "shift_strength", "dynamics_strength", default=None)
    if value is None:
        return "unknown"
    return str(value)


def reward_of(record: Record) -> float:
    return float(_get(record, "reward", "return", "episode_return", default=0.0))


def success_of(record: Record) -> bool:
    return bool(_get(record, "success", "is_success", "solved", default=False))


def collision_of(record: Record) -> bool:
    return bool(_get(record, "collision", "collided", "is_collision", default=False))


def summarize_episode_records(records: Iterable[Record], *, prefix: str = "") -> Dict[str, Dict[str, Any]]:
    data = list(records)
    name_prefix = f"{prefix}_" if prefix else ""
    if _HAS_COMMON_METRICS:
        common_records = _to_common_episode_records(data)
        return {
            "return": _metric_to_dict(
                _common_summarize_numeric(common_records, "reward", name=f"{name_prefix}return")
            ),
            "sr": _metric_to_dict(
                _common_summarize_binary_rate(common_records, "success", name=f"{name_prefix}sr")
            ),
            "cr": _metric_to_dict(
                _common_summarize_binary_rate(common_records, "collision", name=f"{name_prefix}cr")
            ),
        }
    return {
        "return": _metric_to_dict(
            _common_summarize_numeric((reward_of(record) for record in data), name=f"{name_prefix}return")
        ),
        "sr": _metric_to_dict(
            _common_summarize_binary_rate((success_of(record) for record in data), name=f"{name_prefix}sr")
        ),
        "cr": _metric_to_dict(
            _common_summarize_binary_rate((collision_of(record) for record in data), name=f"{name_prefix}cr")
        ),
    }


def summarize_by(records: Iterable[Record], key: RecordKey) -> Dict[str, Dict[str, Dict[str, Any]]]:
    data = list(records)
    return {
        str(group): summarize_episode_records(group_records_list)
        for group, group_records_list in _group_any_records(data, key).items()
    }


def summarize_by_algorithm(records: Iterable[Record]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    return summarize_by(records, algorithm_key)


def summarize_by_dynamics_condition(records: Iterable[Record]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    return summarize_by(records, condition_key)


def summarize_by_shift_strength(records: Iterable[Record]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    return summarize_by(records, perturbation_strength_key)


def relative_improvement_table(
    records: Iterable[Record],
    *,
    reference_algorithm: str = "zero_shot_source",
    metric_name: str = "return",
) -> Dict[str, float]:
    by_algorithm = summarize_by_algorithm(records)
    if reference_algorithm not in by_algorithm:
        return {}

    reference = float(by_algorithm[reference_algorithm][metric_name]["value"])
    improvements: Dict[str, float] = {}
    for algorithm, summary in by_algorithm.items():
        value = float(summary[metric_name]["value"])
        improvements[algorithm] = _relative_change_percent(value, reference)
    return improvements


def pairwise_relative_improvement(
    records: Iterable[Record],
    *,
    target_algorithm: str,
    reference_algorithm: str,
    metric_name: str = "return",
    group_key: Optional[RecordKey] = None,
) -> Dict[str, float]:
    data = list(records)
    if group_key is None:
        group_key = lambda _record: "all"

    result: Dict[str, float] = {}
    for group, grouped_records in _group_any_records(data, group_key).items():
        by_algorithm = summarize_by_algorithm(grouped_records)
        if target_algorithm not in by_algorithm or reference_algorithm not in by_algorithm:
            continue
        target = float(by_algorithm[target_algorithm][metric_name]["value"])
        reference = float(by_algorithm[reference_algorithm][metric_name]["value"])
        result[str(group)] = _relative_change_percent(target, reference)
    return result


def recovery_rate_table(
    records: Iterable[Record],
    *,
    source_algorithm: str = "source_domain",
    zero_shot_algorithm: str = "zero_shot_source",
    metric_name: str = "return",
    group_key: Optional[RecordKey] = None,
) -> Dict[str, Dict[str, float]]:
    data = list(records)
    if group_key is None:
        group_key = lambda _record: "all"

    recovery: Dict[str, Dict[str, float]] = {}
    for group, grouped_records in _group_any_records(data, group_key).items():
        by_algorithm = summarize_by_algorithm(grouped_records)
        if source_algorithm not in by_algorithm or zero_shot_algorithm not in by_algorithm:
            continue
        source = float(by_algorithm[source_algorithm][metric_name]["value"])
        zero = float(by_algorithm[zero_shot_algorithm][metric_name]["value"])
        denominator = source - zero
        group_result: Dict[str, float] = {}
        for algorithm, summary in by_algorithm.items():
            value = float(summary[metric_name]["value"])
            group_result[algorithm] = (value - zero) / denominator if denominator != 0.0 else math.nan
        recovery[str(group)] = group_result
    return recovery


def coerce_episode_records(records: Iterable[Mapping[str, Any]]) -> Tuple[EpisodeRecord, ...]:
    return tuple(_to_common_episode_records(list(records)))


def _group_any_records(records: Iterable[Record], key: RecordKey) -> Dict[Any, List[Record]]:
    groups: Dict[Any, List[Record]] = {}
    for record in records:
        groups.setdefault(key(record), []).append(record)
    return groups


def _relative_change_percent(value: float, reference: float) -> float:
    try:
        return float(_common_relative_change(value, reference, percent=True))
    except TypeError:
        return 100.0 * float(_common_relative_change(value, reference))


def _to_common_episode_records(records: Sequence[Record]) -> List[EpisodeRecord]:
    converted: List[EpisodeRecord] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping) and isinstance(record, EpisodeRecord):
            converted.append(record)
            continue

        row = _record_mapping(record, index)
        if hasattr(EpisodeRecord, "from_mapping"):
            converted.append(EpisodeRecord.from_mapping(row))  # type: ignore[attr-defined]
        else:
            converted.append(
                EpisodeRecord(
                    episode_id=str(row.get("episode_id", index)),
                    algorithm=str(row.get("method", "unknown")),
                    reward=float(row.get("reward", 0.0)),
                    success=bool(row.get("success", False)),
                    collision=bool(row.get("collision", False)),
                    condition=str(row.get("condition", "default")),
                    metadata={key: value for key, value in row.items() if key not in {"method", "reward"}},
                )
            )
    return converted


def _record_mapping(record: Record, index: int) -> Dict[str, Any]:
    if isinstance(record, Mapping):
        source = dict(record)
    else:
        source = {
            "episode_id": _get(record, "episode_id", default=index),
            "method": algorithm_key(record),
            "reward": reward_of(record),
            "success": success_of(record),
            "collision": collision_of(record),
            "condition": condition_key(record),
        }

    extras = source.get("metadata")
    if isinstance(extras, Mapping):
        source.update(extras)
    extras = source.get("extras")
    if isinstance(extras, Mapping):
        source.update(extras)

    if "method" not in source:
        source["method"] = source.get("algorithm", source.get("baseline", "unknown"))
    if "reward" not in source:
        source["reward"] = source.get("return", source.get("episode_return", 0.0))
    if "success" not in source:
        source["success"] = source.get("is_success", False)
    if "collision" not in source:
        source["collision"] = source.get("collided", False)
    if "condition" not in source:
        source["condition"] = source.get("dynamics_condition", "default")
    if "episode_id" not in source:
        source["episode_id"] = str(index)
    return source
