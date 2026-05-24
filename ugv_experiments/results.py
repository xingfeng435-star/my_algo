from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


Record = Dict[str, Any]


def load_records(path: Path) -> List[Record]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return _load_jsonl(path)
    if suffix == ".csv":
        return _load_csv(path)
    return _load_json(path)


def load_records_if_present(path: Optional[Path]) -> List[Record]:
    if path is None or not path.exists():
        return []
    return load_records(path)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(dict(record), ensure_ascii=False, sort_keys=True) for record in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def filter_records(
    records: Iterable[Mapping[str, Any]],
    *,
    run_id: Optional[str] = None,
    method: Optional[str] = None,
    perception_config_id: Optional[int] = None,
    scene_config_id: Optional[int] = None,
    dynamics_shift_id: Optional[int] = None,
    rule_id: Optional[int] = None,
) -> List[Record]:
    selected: List[Record] = []
    for record in records:
        if run_id is not None and str(_read(record, "run_id", "mlagents_run_id", default="")) != run_id:
            continue
        if method is not None and str(_read(record, "method", "algorithm", default="")) != method:
            continue
        if perception_config_id is not None and _optional_int(_read(record, "perception_config_id")) != perception_config_id:
            continue
        if scene_config_id is not None and _optional_int(_read(record, "scene_config_id")) != scene_config_id:
            continue
        if dynamics_shift_id is not None and _optional_int(_read(record, "dynamics_shift_id")) != dynamics_shift_id:
            continue
        if rule_id is not None and _optional_int(_read(record, "rule_id")) != rule_id:
            continue
        selected.append(dict(record))
    return selected


def mean_return(records: Iterable[Mapping[str, Any]]) -> Optional[float]:
    values = [
        float(value)
        for value in (_read(record, "episode_return", "return", "reward", default=None) for record in records)
        if value is not None
    ]
    if not values:
        return None
    return sum(values) / len(values)


def mean_return_for_run(records: Iterable[Mapping[str, Any]], run_id: str) -> Optional[float]:
    return mean_return(filter_records(records, run_id=run_id))


def require_mean_return(records: Iterable[Mapping[str, Any]], run_id: str) -> float:
    value = mean_return_for_run(records, run_id)
    if value is None:
        raise RuntimeError(f"No episode return records found for run_id={run_id!r}.")
    return value


def vector_value(record: Mapping[str, Any], *names: str, length: Optional[int] = None) -> List[float]:
    value = _read(record, *names, default=None)
    if value is None:
        label = "/".join(names)
        raise ValueError(f"Missing vector field: {label}")
    parsed = _parse_vector(value)
    if length is not None and len(parsed) != length:
        label = "/".join(names)
        raise ValueError(f"{label} must contain {length} values, got {len(parsed)}")
    return parsed


def scalar_value(record: Mapping[str, Any], *names: str, default: Optional[float] = None) -> float:
    value = _read(record, *names, default=default)
    if value is None:
        label = "/".join(names)
        raise ValueError(f"Missing scalar field: {label}")
    return float(value)


def int_value(record: Mapping[str, Any], *names: str, default: Optional[int] = None) -> int:
    value = _read(record, *names, default=default)
    if value is None:
        label = "/".join(names)
        raise ValueError(f"Missing integer field: {label}")
    return int(float(value))


def _load_json(path: Path) -> List[Record]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [dict(record) for record in data if isinstance(record, Mapping)]
    if isinstance(data, Mapping):
        for key in ("episodes", "records", "rows"):
            rows = data.get(key)
            if isinstance(rows, list):
                return [dict(record) for record in rows if isinstance(record, Mapping)]
    raise ValueError(f"Could not find episode records in {path}")


def _load_jsonl(path: Path) -> List[Record]:
    records: List[Record] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if isinstance(record, Mapping):
            records.append(dict(record))
    return records


def _load_csv(path: Path) -> List[Record]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _read(record: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in record:
            return record[name]
    for container_name in ("metadata", "extras"):
        container = record.get(container_name)
        if isinstance(container, Mapping):
            for name in names:
                if name in container:
                    return container[name]
    return default


def _optional_int(value: Any) -> Optional[int]:
    if value in (None, ""):
        return None
    return int(float(value))


def _parse_vector(value: Any) -> List[float]:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            loaded = json.loads(stripped)
            if not isinstance(loaded, Sequence):
                raise ValueError(f"Expected vector JSON array, got {value!r}")
            return [float(item) for item in loaded]
        return [float(part) for part in stripped.replace(";", ",").split(",") if part.strip()]
    if isinstance(value, Sequence):
        return [float(item) for item in value]
    raise ValueError(f"Expected vector value, got {value!r}")
