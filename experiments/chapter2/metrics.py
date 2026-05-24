from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

try:
    from ugv_experiments.metrics import (  # type: ignore
        EpisodeRecord,
        MetricValue,
        group_records as _common_group_records,
        summarize_binary_rate as _common_summarize_binary_rate,
    )
except Exception:  # pragma: no cover - fallback for standalone metric use.
    EpisodeRecord = object  # type: ignore

    @dataclass(frozen=True)
    class MetricValue:  # type: ignore
        name: str
        value: float
        count: int

    _common_group_records = None
    _common_summarize_binary_rate = None


Record = Mapping[str, object]


@dataclass(frozen=True)
class Chapter2Metrics:
    sr: float
    cr: float
    wgsr: float
    episodes: int

    def as_dict(self) -> Dict[str, object]:
        return {
            "SR": self.sr,
            "CR": self.cr,
            "WGSR": self.wgsr,
            "episodes": self.episodes,
        }


def _get(record: object, *names: str, default: object = None) -> object:
    if isinstance(record, Mapping):
        for name in names:
            if name in record:
                return record[name]
    for name in names:
        if hasattr(record, name):
            return getattr(record, name)
    return default


def _as_bool(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "success", "collision", "collided"}
    return bool(value)


def _as_int(value: object, default: int = 0) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _binary_rate(records: Sequence[object], predicate: Callable[[object], bool], name: str) -> MetricValue:
    count = len(records)
    numerator = sum(1 for record in records if predicate(record))
    value = 100.0 * numerator / count if count else 0.0
    return MetricValue(name=name, value=value, count=count, unit="%")


def is_success(record: object) -> bool:
    value = _get(record, "success", "is_success", "succeeded", default=None)
    if value is not None:
        return _as_bool(value)
    outcome = _get(record, "outcome", "termination_reason", default="")
    return str(outcome).strip().lower() in {"success", "goal", "target_found"}


def is_collision(record: object) -> bool:
    value = _get(record, "collision", "collided", "has_collision", default=None)
    if value is not None:
        return _as_bool(value)
    outcome = _get(record, "outcome", "termination_reason", default="")
    return str(outcome).strip().lower() in {"collision", "collided", "crash"}


def success_rate(records: Iterable[object]) -> MetricValue:
    materialized = list(records)
    return _binary_rate(materialized, is_success, "SR")


def collision_rate(records: Iterable[object]) -> MetricValue:
    materialized = list(records)
    return _binary_rate(materialized, is_collision, "CR")


def record_domain_key(record: object) -> Tuple[int, int]:
    return (
        _as_int(_get(record, "perception_config_id", "perception_id", "p_id", default=0)),
        _as_int(_get(record, "scene_config_id", "scene_id", "s_id", default=0)),
    )


def record_difficulty(record: object) -> int:
    explicit = _get(record, "difficulty", "difficulty_level", default=None)
    if explicit is not None:
        return _as_int(explicit)
    perception_id, scene_id = record_domain_key(record)
    return max(_config_difficulty(perception_id), _config_difficulty(scene_id))


def _config_difficulty(config_id: int) -> int:
    if config_id <= 0:
        return 0
    return ((config_id - 1) % 3) + 1


def wgsr(records: Iterable[object], difficulty_weights: Optional[Mapping[int, float]] = None) -> MetricValue:
    materialized = list(records)
    if not materialized:
        return MetricValue(name="WGSR", value=0.0, count=0, unit="%")

    if difficulty_weights:
        weighted_groups: Dict[int, List[object]] = {}
        for record in materialized:
            weighted_groups.setdefault(record_difficulty(record), []).append(record)
        group_rates = [
            success_rate(group).value
            for difficulty, group in weighted_groups.items()
            if difficulty in difficulty_weights
        ]
    else:
        grouped: Dict[object, List[object]] = {}
        for record in materialized:
            explicit_group = _get(record, "group", "condition", default=None)
            key = explicit_group if explicit_group is not None else record_domain_key(record)
            grouped.setdefault(key, []).append(record)
        group_rates = [success_rate(group).value for group in grouped.values()]

    if not group_rates:
        return MetricValue(name="WGSR", value=0.0, count=0, unit="%")
    return MetricValue(name="WGSR", value=min(group_rates), count=len(group_rates), unit="%")


def summarize_chapter2_metrics(
    records: Iterable[object],
    *,
    difficulty_weights: Optional[Mapping[int, float]] = None,
) -> Chapter2Metrics:
    materialized = list(records)
    sr = success_rate(materialized)
    cr = collision_rate(materialized)
    weighted = wgsr(materialized, difficulty_weights=difficulty_weights)
    return Chapter2Metrics(sr=sr.value, cr=cr.value, wgsr=weighted.value, episodes=len(materialized))


def group_records(records: Iterable[object], key: str) -> Dict[object, List[object]]:
    materialized = list(records)
    if _common_group_records is not None and not any(isinstance(record, Mapping) for record in materialized):
        try:
            return _common_group_records(materialized, key)  # type: ignore[misc]
        except TypeError:
            pass

    grouped: MutableMapping[object, List[object]] = {}
    for record in materialized:
        grouped.setdefault(_get(record, key, default="unknown"), []).append(record)
    return dict(grouped)


def summarize_by(records: Iterable[object], key: str) -> Dict[str, Dict[str, object]]:
    return {
        str(group): summarize_chapter2_metrics(group_records).as_dict()
        for group, group_records in sorted(group_records(records, key).items(), key=lambda item: str(item[0]))
    }
