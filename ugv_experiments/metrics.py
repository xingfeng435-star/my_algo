from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union


RecordKey = Union[str, Callable[["EpisodeRecord"], Any]]


def _none_if_empty(value: Any) -> Any:
    if value == "":
        return None
    return value


def _optional_float(value: Any) -> Optional[float]:
    value = _none_if_empty(value)
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    return float(value)


def _optional_int(value: Any) -> Optional[int]:
    value = _none_if_empty(value)
    if value is None:
        return None
    return int(float(value))


def _optional_bool(value: Any) -> Optional[bool]:
    value = _none_if_empty(value)
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "success", "hit"}:
        return True
    if normalized in {"0", "false", "no", "n", "fail", "failure", "miss"}:
        return False
    raise ValueError(f"cannot parse boolean value: {value!r}")


@dataclass(frozen=True)
class EpisodeRecord:
    """A chapter-neutral result row for one evaluation episode."""

    method: str
    episode_id: Optional[str] = None
    chapter_mode: Optional[int] = None
    seed: Optional[int] = None
    reward: Optional[float] = None
    success: Optional[bool] = None
    collision: Optional[bool] = None
    steps: Optional[int] = None
    group: Optional[str] = None
    condition: Optional[str] = None
    perception_config_id: Optional[int] = None
    scene_config_id: Optional[int] = None
    dynamics_shift_id: Optional[int] = None
    rule_id: Optional[int] = None
    rule_occupied_steps: Optional[float] = None
    rule_violation: Optional[bool] = None
    rule_steps: Optional[float] = None
    trainable_params: Optional[float] = None
    total_params: Optional[float] = None
    extras: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "EpisodeRecord":
        known = {
            "method",
            "episode_id",
            "chapter_mode",
            "seed",
            "reward",
            "success",
            "collision",
            "steps",
            "group",
            "condition",
            "perception_config_id",
            "scene_config_id",
            "dynamics_shift_id",
            "rule_id",
            "rule_occupied_steps",
            "rule_violation",
            "rule_steps",
            "trainable_params",
            "total_params",
        }
        extras = {key: value for key, value in row.items() if key not in known}
        method = str(row.get("method", "unknown"))
        return cls(
            method=method,
            episode_id=None if row.get("episode_id") is None else str(row.get("episode_id")),
            chapter_mode=_optional_int(row.get("chapter_mode")),
            seed=_optional_int(row.get("seed")),
            reward=_optional_float(row.get("reward")),
            success=_optional_bool(row.get("success")),
            collision=_optional_bool(row.get("collision")),
            steps=_optional_int(row.get("steps")),
            group=None if row.get("group") is None else str(row.get("group")),
            condition=None if row.get("condition") is None else str(row.get("condition")),
            perception_config_id=_optional_int(row.get("perception_config_id")),
            scene_config_id=_optional_int(row.get("scene_config_id")),
            dynamics_shift_id=_optional_int(row.get("dynamics_shift_id")),
            rule_id=_optional_int(row.get("rule_id")),
            rule_occupied_steps=_optional_float(row.get("rule_occupied_steps")),
            rule_violation=_optional_bool(row.get("rule_violation")),
            rule_steps=_optional_float(row.get("rule_steps")),
            trainable_params=_optional_float(row.get("trainable_params")),
            total_params=_optional_float(row.get("total_params")),
            extras=extras,
        )

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetricValue:
    name: str
    value: float
    count: int
    unit: str = ""
    numerator: Optional[float] = None
    denominator: Optional[float] = None
    std: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_episode_csv(path: Path) -> List[EpisodeRecord]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [EpisodeRecord.from_mapping(row) for row in csv.DictReader(handle)]


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def records_from_dicts(rows: Iterable[Mapping[str, Any]]) -> List[EpisodeRecord]:
    return [EpisodeRecord.from_mapping(row) for row in rows]


def _key_value(record: EpisodeRecord, key: RecordKey) -> Any:
    if callable(key):
        return key(record)
    return getattr(record, key)


def group_records(records: Iterable[EpisodeRecord], key: RecordKey) -> Dict[Any, List[EpisodeRecord]]:
    grouped: MutableMapping[Any, List[EpisodeRecord]] = defaultdict(list)
    for record in records:
        grouped[_key_value(record, key)].append(record)
    return dict(grouped)


def _values(records: Iterable[EpisodeRecord], attr: str) -> List[float]:
    values: List[float] = []
    for record in records:
        value = getattr(record, attr)
        if value is not None:
            values.append(float(value))
    return values


def _std(values: Sequence[float]) -> Optional[float]:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def summarize_numeric(records: Iterable[EpisodeRecord], attr: str, *, name: Optional[str] = None) -> MetricValue:
    values = _values(records, attr)
    if not values:
        return MetricValue(name=name or attr, value=float("nan"), count=0)
    return MetricValue(
        name=name or attr,
        value=sum(values) / len(values),
        count=len(values),
        std=_std(values),
    )


def summarize_binary_rate(
    records: Iterable[EpisodeRecord],
    attr: str,
    *,
    name: Optional[str] = None,
    scale: float = 100.0,
) -> MetricValue:
    values: List[bool] = []
    for record in records:
        value = getattr(record, attr)
        if value is not None:
            values.append(bool(value))
    if not values:
        return MetricValue(name=name or attr, value=float("nan"), count=0, unit="%")
    numerator = sum(1 for value in values if value)
    denominator = len(values)
    return MetricValue(
        name=name or attr,
        value=scale * numerator / denominator,
        count=denominator,
        unit="%" if scale == 100.0 else "",
        numerator=float(numerator),
        denominator=float(denominator),
    )


def summarize_fraction(
    records: Iterable[EpisodeRecord],
    numerator_attr: str,
    denominator_attr: str,
    *,
    name: Optional[str] = None,
    scale: float = 100.0,
) -> MetricValue:
    numerator = 0.0
    denominator = 0.0
    count = 0
    for record in records:
        num = getattr(record, numerator_attr)
        den = getattr(record, denominator_attr)
        if num is not None and den not in (None, 0):
            numerator += float(num)
            denominator += float(den)
            count += 1
    if denominator == 0.0:
        return MetricValue(name=name or numerator_attr, value=float("nan"), count=0, unit="%")
    return MetricValue(
        name=name or numerator_attr,
        value=scale * numerator / denominator,
        count=count,
        unit="%" if scale == 100.0 else "",
        numerator=numerator,
        denominator=denominator,
    )


def worst_group_rate(
    records: Iterable[EpisodeRecord],
    group_key: RecordKey = "group",
    *,
    success_attr: str = "success",
    name: str = "WGSR",
    scale: float = 100.0,
) -> MetricValue:
    grouped = group_records(records, group_key)
    rates = [
        summarize_binary_rate(group, success_attr, name=name, scale=scale).value
        for group_key_value, group in grouped.items()
        if group_key_value is not None
    ]
    rates = [rate for rate in rates if not math.isnan(rate)]
    if not rates:
        return MetricValue(name=name, value=float("nan"), count=0, unit="%")
    return MetricValue(name=name, value=min(rates), count=len(rates), unit="%" if scale == 100.0 else "")


def metric_dict(metrics: Iterable[MetricValue]) -> Dict[str, Dict[str, Any]]:
    return {metric.name: metric.as_dict() for metric in metrics}


def relative_change(value: float, baseline: float, *, percent: bool = True) -> float:
    if baseline == 0:
        return float("nan")
    change = (value - baseline) / abs(baseline)
    return change * 100.0 if percent else change


def percentage_point_change(value: float, baseline: float) -> float:
    return value - baseline
