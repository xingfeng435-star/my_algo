from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, MutableMapping, Optional


CHAPTER2_MODE = 2
CHAPTER3_MODE = 3
CHAPTER4_MODE = 4
VALID_CHAPTER_MODES = {CHAPTER2_MODE, CHAPTER3_MODE, CHAPTER4_MODE}


def _as_float(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    return float(value)


def constant_sampler(value: Any) -> Dict[str, Any]:
    """Return the ML-Agents YAML shape for a constant environment parameter."""

    return {
        "sampler_type": "constant",
        "sampler_parameters": {
            "value": _as_float(value),
        },
    }


@dataclass(frozen=True)
class UnityParameterSet:
    """Resolved per-run Unity EnvironmentParameters.

    The Unity side reads these values with Academy.EnvironmentParameters.
    The same object can be serialized into ML-Agents trainer YAML or pushed
    through EnvironmentParametersChannel for low-level Python rollouts.
    """

    chapter_mode: int
    values: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.chapter_mode not in VALID_CHAPTER_MODES:
            raise ValueError(f"chapter_mode must be one of {sorted(VALID_CHAPTER_MODES)}, got {self.chapter_mode}")
        merged = dict(self.values)
        merged["chapter_mode"] = self.chapter_mode
        object.__setattr__(self, "values", merged)

    def with_values(self, **updates: Any) -> "UnityParameterSet":
        merged = dict(self.values)
        merged.update(updates)
        return UnityParameterSet(chapter_mode=int(merged["chapter_mode"]), values=merged)

    def as_plain_dict(self) -> Dict[str, float]:
        return {key: _as_float(value) for key, value in self.values.items()}

    def as_mlagents_environment_parameters(self) -> Dict[str, Dict[str, Any]]:
        return {key: constant_sampler(value) for key, value in self.as_plain_dict().items()}


def build_unity_parameters(
    chapter_mode: int,
    *,
    seed: Optional[int] = None,
    scene_config_id: Optional[int] = None,
    perception_config_id: Optional[int] = None,
    dynamics_shift_id: Optional[int] = None,
    rule_id: Optional[int] = None,
    extras: Optional[Mapping[str, Any]] = None,
) -> UnityParameterSet:
    """Build a chapter-safe Unity parameter set.

    Explicit modes keep chapters from leaking into each other:
    - chapter 2 keeps dynamics and rule layers disabled.
    - chapter 3 enables dynamics and disables rule layers.
    - chapter 4 enables rule layers and keeps dynamics clean.
    """

    if chapter_mode not in VALID_CHAPTER_MODES:
        raise ValueError(f"chapter_mode must be one of {sorted(VALID_CHAPTER_MODES)}, got {chapter_mode}")

    values: MutableMapping[str, Any] = {}
    if seed is not None:
        values["seed"] = int(seed)

    values["scene_config_id"] = 0 if scene_config_id is None else int(scene_config_id)
    values["perception_config_id"] = 0 if perception_config_id is None else int(perception_config_id)

    if chapter_mode == CHAPTER2_MODE:
        values["dynamics_enabled"] = 0
        values["rule_layer_enabled"] = 0
        values["dynamics_shift_id"] = 0
        values["rule_id"] = 0
    elif chapter_mode == CHAPTER3_MODE:
        values["dynamics_enabled"] = 1
        values["rule_layer_enabled"] = 0
        values["dynamics_shift_id"] = 0 if dynamics_shift_id is None else int(dynamics_shift_id)
        values["rule_id"] = 0
    elif chapter_mode == CHAPTER4_MODE:
        values["dynamics_enabled"] = 0
        values["rule_layer_enabled"] = 1
        values["dynamics_shift_id"] = 0
        values["rule_id"] = 0 if rule_id is None else int(rule_id)

    if extras:
        values.update(extras)

    return UnityParameterSet(chapter_mode=chapter_mode, values=values)
