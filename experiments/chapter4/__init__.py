"""Chapter 4 RCPA experiment helpers."""

from .rcpa import (
    DEFAULT_CONSISTENCY_WEIGHT,
    DEFAULT_ETA_DIM,
    DEFAULT_FEATURE_DIM,
    DEFAULT_FORBID_PENALTY,
    DEFAULT_RULE_EMBED_DIM,
    DEFAULT_SOFT_PENALTY,
    FiLMLayer,
    RCPAModulator,
    RuleConditionSpec,
    RuleEncoder,
    default_rule_consistency_loss,
    encode_rule_condition,
    rule_one_hot,
    rule_reward,
)
from .rcpa_training import RCPATrainingConfig, RCPATrainingResult, train_rcpa, train_rcpa_from_path

__all__ = [
    "DEFAULT_CONSISTENCY_WEIGHT",
    "DEFAULT_ETA_DIM",
    "DEFAULT_FEATURE_DIM",
    "DEFAULT_FORBID_PENALTY",
    "DEFAULT_RULE_EMBED_DIM",
    "DEFAULT_SOFT_PENALTY",
    "FiLMLayer",
    "RCPAModulator",
    "RuleConditionSpec",
    "RuleEncoder",
    "default_rule_consistency_loss",
    "encode_rule_condition",
    "rule_one_hot",
    "rule_reward",
    "RCPATrainingConfig",
    "RCPATrainingResult",
    "train_rcpa",
    "train_rcpa_from_path",
]
