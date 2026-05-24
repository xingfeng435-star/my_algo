from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Tuple

from ugv_experiments.parameters import CHAPTER4_MODE


BASELINE_NO_ADAPTATION = "no_adaptation"
BASELINE_FULL_FINE_TUNING = "full_fine_tuning"
BASELINE_P3O = "p3o_ppo"
BASELINE_REWARD_MACHINE = "reward_machine_ppo"
BASELINE_RCPA = "rcpa"


@dataclass(frozen=True)
class AlgorithmDefinition:
    """Chapter-4 comparison algorithm metadata."""

    key: str
    display_name: str
    family: str
    adapts_to_new_rules: bool
    preserves_r0_policy: bool
    trainable_scope: str
    parameter_efficiency_rank: int
    rule_conditioning: str
    notes: str
    trainer_overrides: Mapping[str, object] = field(default_factory=dict)
    tags: Tuple[str, ...] = ()

    def as_dict(self) -> Dict[str, object]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "family": self.family,
            "chapter_mode": CHAPTER4_MODE,
            "adapts_to_new_rules": self.adapts_to_new_rules,
            "preserves_r0_policy": self.preserves_r0_policy,
            "trainable_scope": self.trainable_scope,
            "parameter_efficiency_rank": self.parameter_efficiency_rank,
            "rule_conditioning": self.rule_conditioning,
            "notes": self.notes,
            "trainer_overrides": dict(self.trainer_overrides),
            "tags": list(self.tags),
        }


ALGORITHM_DEFINITIONS: Dict[str, AlgorithmDefinition] = {
    BASELINE_NO_ADAPTATION: AlgorithmDefinition(
        key=BASELINE_NO_ADAPTATION,
        display_name="No Adaptation",
        family="frozen_policy",
        adapts_to_new_rules=False,
        preserves_r0_policy=True,
        trainable_scope="none",
        parameter_efficiency_rank=1,
        rule_conditioning="none",
        notes="Evaluate the R0 policy directly under R1/R2 without updating policy weights.",
        tags=("control", "zero_update", "r0_reference"),
    ),
    BASELINE_FULL_FINE_TUNING: AlgorithmDefinition(
        key=BASELINE_FULL_FINE_TUNING,
        display_name="Full Fine-tuning",
        family="ppo",
        adapts_to_new_rules=True,
        preserves_r0_policy=False,
        trainable_scope="all policy and value network parameters",
        parameter_efficiency_rank=5,
        rule_conditioning="implicit through environment reward",
        notes="Continue PPO training on the target rule with all network weights unfrozen.",
        trainer_overrides={"freeze_base_policy": False, "rule_layer_enabled": False},
        tags=("upper_capacity", "ppo"),
    ),
    BASELINE_P3O: AlgorithmDefinition(
        key=BASELINE_P3O,
        display_name="P3O-style PPO",
        family="ppo_regularized",
        adapts_to_new_rules=True,
        preserves_r0_policy=True,
        trainable_scope="policy parameters regularized against the R0 policy",
        parameter_efficiency_rank=4,
        rule_conditioning="target-rule reward plus proximity regularization",
        notes="PPO adaptation with a penalty that discourages large drift from the source policy.",
        trainer_overrides={"source_policy_regularization": "kl", "rule_layer_enabled": False},
        tags=("regularized", "ppo", "policy_proximity"),
    ),
    BASELINE_REWARD_MACHINE: AlgorithmDefinition(
        key=BASELINE_REWARD_MACHINE,
        display_name="Reward Machine PPO",
        family="state_augmented_ppo",
        adapts_to_new_rules=True,
        preserves_r0_policy=False,
        trainable_scope="policy/value network over task state and reward-machine state",
        parameter_efficiency_rank=3,
        rule_conditioning="discrete automaton state appended to observation",
        notes="Encode rule progress as a reward-machine state and train PPO on the augmented MDP.",
        trainer_overrides={"reward_machine_state": True, "rule_layer_enabled": False},
        tags=("reward_machine", "ppo", "state_augmentation"),
    ),
    BASELINE_RCPA: AlgorithmDefinition(
        key=BASELINE_RCPA,
        display_name="RCPA",
        family="rule_conditioned_adapter",
        adapts_to_new_rules=True,
        preserves_r0_policy=True,
        trainable_scope="rule encoder and FiLM adapter parameters",
        parameter_efficiency_rank=2,
        rule_conditioning="R0/R1/R2 one-hot plus local rule-region state eta",
        notes="Freeze the base policy and adapt through a compact rule-conditioned policy adapter.",
        trainer_overrides={"freeze_base_policy": True, "rule_layer_enabled": True},
        tags=("proposed", "adapter", "film", "rule_conditioned"),
    ),
}


def get_algorithm_definition(key: str) -> AlgorithmDefinition:
    try:
        return ALGORITHM_DEFINITIONS[normalize_algorithm_key(key)]
    except KeyError as exc:
        known = ", ".join(sorted(ALGORITHM_DEFINITIONS))
        raise ValueError(f"Unknown chapter-4 algorithm {key!r}; expected one of: {known}") from exc


def normalize_algorithm_key(name: Optional[str]) -> str:
    if not name:
        return BASELINE_RCPA
    token = name.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "none": BASELINE_NO_ADAPTATION,
        "noadaptation": BASELINE_NO_ADAPTATION,
        "no_adapt": BASELINE_NO_ADAPTATION,
        "fine_tuning": BASELINE_FULL_FINE_TUNING,
        "finetuning": BASELINE_FULL_FINE_TUNING,
        "full_ft": BASELINE_FULL_FINE_TUNING,
        "p3o": BASELINE_P3O,
        "p3o_style_ppo": BASELINE_P3O,
        "reward_machine": BASELINE_REWARD_MACHINE,
        "rm_ppo": BASELINE_REWARD_MACHINE,
        "rcpa": BASELINE_RCPA,
    }
    return aliases.get(token, token)


def iter_algorithm_definitions(keys: Optional[Iterable[str]] = None) -> Tuple[AlgorithmDefinition, ...]:
    if keys is None:
        order = (
            BASELINE_NO_ADAPTATION,
            BASELINE_FULL_FINE_TUNING,
            BASELINE_P3O,
            BASELINE_REWARD_MACHINE,
            BASELINE_RCPA,
        )
    else:
        order = tuple(normalize_algorithm_key(key) for key in keys)
    return tuple(get_algorithm_definition(key) for key in order)


def algorithm_catalog() -> Dict[str, Dict[str, object]]:
    return {key: definition.as_dict() for key, definition in ALGORITHM_DEFINITIONS.items()}
