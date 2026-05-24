from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import yaml

from .parameters import UnityParameterSet


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAINER_CONFIG = PROJECT_ROOT / "config" / "ugv_search.yaml"


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def dump_yaml(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)


def build_trainer_config(
    parameters: UnityParameterSet,
    *,
    base_config_path: Path = DEFAULT_TRAINER_CONFIG,
    max_steps: Optional[int] = None,
    summary_freq: Optional[int] = None,
) -> Dict[str, Any]:
    config = deepcopy(load_yaml(base_config_path))
    config["environment_parameters"] = parameters.as_mlagents_environment_parameters()

    if max_steps is not None or summary_freq is not None:
        behaviors = config.get("behaviors", {})
        for behavior in behaviors.values():
            if max_steps is not None:
                behavior["max_steps"] = int(max_steps)
            if summary_freq is not None:
                behavior["summary_freq"] = int(summary_freq)

    return config


def write_trainer_config(
    parameters: UnityParameterSet,
    output_path: Path,
    *,
    base_config_path: Path = DEFAULT_TRAINER_CONFIG,
    max_steps: Optional[int] = None,
    summary_freq: Optional[int] = None,
) -> Dict[str, Any]:
    config = build_trainer_config(
        parameters,
        base_config_path=base_config_path,
        max_steps=max_steps,
        summary_freq=summary_freq,
    )
    dump_yaml(config, output_path)
    return config
