from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Mapping, Optional, Tuple

from ugv_experiments.parameters import CHAPTER3_MODE


ARC_OBJECTIVE_WEIGHTS = {
    "source_consistency": 1.0,
    "residual_regularization": 0.1,
    "action_continuity": 0.05,
}


@dataclass(frozen=True)
class BaselineSpec:
    """Chapter 3 comparison algorithm descriptor.

    These specs describe algorithm families, logging fields, and training
    options consumed by the chapter-3 launch and ARC residual training code.
    """

    key: str
    display_name: str
    family: str
    source_policy: str
    trains_source_policy: bool
    trains_residual_policy: bool
    uses_dynamics_randomization: bool
    uses_source_consistency: bool
    uses_residual_regularization: bool
    uses_action_continuity: bool
    objective_weights: Mapping[str, float] = field(default_factory=dict)
    notes: str = ""
    tags: Tuple[str, ...] = field(default_factory=tuple)
    trainer_overrides: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "family": self.family,
            "chapter_mode": CHAPTER3_MODE,
            "source_policy": self.source_policy,
            "trains_source_policy": self.trains_source_policy,
            "trains_residual_policy": self.trains_residual_policy,
            "uses_dynamics_randomization": self.uses_dynamics_randomization,
            "uses_source_consistency": self.uses_source_consistency,
            "uses_residual_regularization": self.uses_residual_regularization,
            "uses_action_continuity": self.uses_action_continuity,
            "objective_weights": dict(self.objective_weights),
            "notes": self.notes,
            "tags": list(self.tags),
            "trainer_overrides": dict(self.trainer_overrides),
        }

    def with_overrides(self, **updates: Any) -> "BaselineSpec":
        return replace(self, **updates)


def _arc_spec(
    *,
    key: str = "arc",
    display_name: str = "ARC",
    objective_weights: Optional[Mapping[str, float]] = None,
    notes: str = "Adaptive residual compensation with a frozen source policy.",
    tags: Tuple[str, ...] = ("arc", "residual", "proposed"),
) -> BaselineSpec:
    weights = dict(ARC_OBJECTIVE_WEIGHTS)
    if objective_weights:
        weights.update(objective_weights)
    return BaselineSpec(
        key=key,
        display_name=display_name,
        family="adaptive_residual_compensation",
        source_policy="frozen_source",
        trains_source_policy=False,
        trains_residual_policy=True,
        uses_dynamics_randomization=False,
        uses_source_consistency=weights.get("source_consistency", 0.0) > 0.0,
        uses_residual_regularization=weights.get("residual_regularization", 0.0) > 0.0,
        uses_action_continuity=weights.get("action_continuity", 0.0) > 0.0,
        objective_weights=weights,
        notes=notes,
        tags=tags,
    )


CHAPTER3_BASELINES: Dict[str, BaselineSpec] = {
    "zero_shot_source": BaselineSpec(
        key="zero_shot_source",
        display_name="Zero-shot source policy",
        family="source_transfer",
        source_policy="frozen_source",
        trains_source_policy=False,
        trains_residual_policy=False,
        uses_dynamics_randomization=False,
        uses_source_consistency=False,
        uses_residual_regularization=False,
        uses_action_continuity=False,
        notes="Evaluate the source-domain policy directly under target dynamics.",
        tags=("baseline", "zero_shot"),
    ),
    "full_finetune": BaselineSpec(
        key="full_finetune",
        display_name="Full fine-tuning",
        family="fine_tuning",
        source_policy="initialized_from_source",
        trains_source_policy=True,
        trains_residual_policy=False,
        uses_dynamics_randomization=False,
        uses_source_consistency=False,
        uses_residual_regularization=False,
        uses_action_continuity=False,
        notes="Continue training all source-policy parameters on the target domain.",
        tags=("baseline", "fine_tune"),
    ),
    "dynamics_randomization": BaselineSpec(
        key="dynamics_randomization",
        display_name="Dynamics Randomization",
        family="domain_randomization",
        source_policy="trained_with_randomized_dynamics",
        trains_source_policy=True,
        trains_residual_policy=False,
        uses_dynamics_randomization=True,
        uses_source_consistency=False,
        uses_residual_regularization=False,
        uses_action_continuity=False,
        notes="Train a robust policy across sampled dynamics before target evaluation.",
        tags=("baseline", "dr"),
    ),
    "residual_rl": BaselineSpec(
        key="residual_rl",
        display_name="Residual RL",
        family="residual_reinforcement_learning",
        source_policy="frozen_source",
        trains_source_policy=False,
        trains_residual_policy=True,
        uses_dynamics_randomization=False,
        uses_source_consistency=False,
        uses_residual_regularization=False,
        uses_action_continuity=False,
        notes="Learn an additive residual on top of the source policy without ARC constraints.",
        tags=("baseline", "residual"),
    ),
    "arc": _arc_spec(),
    "arc_no_source_consistency": _arc_spec(
        key="arc_no_source_consistency",
        display_name="ARC w/o source consistency",
        objective_weights={"source_consistency": 0.0},
        notes="ARC ablation that removes the source-domain consistency constraint.",
        tags=("ablation", "arc", "no_source_consistency"),
    ),
    "arc_no_residual_regularization": _arc_spec(
        key="arc_no_residual_regularization",
        display_name="ARC w/o residual regularization",
        objective_weights={"residual_regularization": 0.0},
        notes="ARC ablation that removes the residual-magnitude penalty.",
        tags=("ablation", "arc", "no_residual_regularization"),
    ),
    "arc_no_action_continuity": _arc_spec(
        key="arc_no_action_continuity",
        display_name="ARC w/o action continuity",
        objective_weights={"action_continuity": 0.0},
        notes="ARC ablation that removes the smooth-action continuity constraint.",
        tags=("ablation", "arc", "no_action_continuity"),
    ),
}


def get_baseline_spec(key: str) -> BaselineSpec:
    try:
        return CHAPTER3_BASELINES[key]
    except KeyError as exc:
        available = ", ".join(sorted(CHAPTER3_BASELINES))
        raise KeyError(f"Unknown chapter 3 baseline '{key}'. Available: {available}") from exc


def list_baseline_specs(*, include_ablations: bool = True) -> Tuple[BaselineSpec, ...]:
    specs = tuple(CHAPTER3_BASELINES[key] for key in CHAPTER3_BASELINES)
    if include_ablations:
        return specs
    return tuple(spec for spec in specs if "ablation" not in spec.tags)


def baseline_registry_as_dict() -> Dict[str, Dict[str, Any]]:
    return {key: spec.as_dict() for key, spec in CHAPTER3_BASELINES.items()}
